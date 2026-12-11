package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type SlotState struct {
	ID int

	// Channel semaphore (cap 1) so waiting callers respect context cancellation.
	sem chan struct{}

	mu                sync.Mutex
	activeLogicalID   string
	activeSessionKey  string
	activePrefixHash  []string
	activeTokens      int
	savedTokens       int
	savedBytes        int64
	lastSaveAt        time.Time
	idleTimer         *time.Timer
	idleGen           uint64
}

func newSlotState(id int) *SlotState {
	s := &SlotState{
		ID:  id,
		sem: make(chan struct{}, 1),
	}
	s.sem <- struct{}{}
	return s
}

func (s *SlotState) acquire(ctx context.Context) error {
	select {
	case <-s.sem:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *SlotState) tryAcquire() bool {
	select {
	case <-s.sem:
		return true
	default:
		return false
	}
}

func (s *SlotState) release() {
	s.sem <- struct{}{}
}

// RAMCacheTracker conservatively mirrors llama-server's in-process -cram LRU cache.
// If llama-server restarts, we clear it so the next request safely restores from NVMe.
type RAMCacheTracker struct {
	mu       sync.Mutex
	maxBytes int64
	order    []ramEntry // most recent at the end
	used     int64
}

type ramEntry struct {
	logicalID string
	bytes     int64
}

func NewRAMCacheTracker(maxBytes int64) *RAMCacheTracker {
	return &RAMCacheTracker{maxBytes: maxBytes}
}

func (r *RAMCacheTracker) Clear() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.order = nil
	r.used = 0
}

func (r *RAMCacheTracker) MarkPresent(logicalID string, estBytes int64) {
	if r.maxBytes <= 0 || logicalID == "" || estBytes <= 0 {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.order {
		if r.order[i].logicalID == logicalID {
			r.used -= r.order[i].bytes
			r.order = append(r.order[:i], r.order[i+1:]...)
			break
		}
	}
	r.order = append(r.order, ramEntry{logicalID: logicalID, bytes: estBytes})
	r.used += estBytes
	for r.used > r.maxBytes && len(r.order) > 0 {
		r.used -= r.order[0].bytes
		r.order = r.order[1:]
	}
}

func (r *RAMCacheTracker) IsHot(logicalID string) bool {
	if r.maxBytes <= 0 || logicalID == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.order {
		if r.order[i].logicalID == logicalID {
			return true
		}
	}
	return false
}

type SchedulerStats struct {
	L1GPUHits         int64   `json:"l1_gpu_hits"`
	L2RAMHits         int64   `json:"l2_ram_hits"`
	L3NVMeRestores    int64   `json:"l3_nvme_restores"`
	ColdMisses        int64   `json:"cold_misses"`
	SavesOK           int64   `json:"saves_ok"`
	SavesBackground   int64   `json:"saves_background"`
	SavesFailed       int64   `json:"saves_failed"`
	RestoresFailed    int64   `json:"restores_failed"`
	Evictions         int64   `json:"evictions"`
	TotalSavedBytes   int64   `json:"total_saved_bytes"`
	TotalRestoredByte int64   `json:"total_restored_bytes"`
	AvgSaveMs         float64 `json:"avg_save_ms"`
	AvgRestoreMs      float64 `json:"avg_restore_ms"`
}

type SlotScheduler struct {
	cfg        Config
	store      *SnapshotStore
	ram        *RAMCacheTracker
	httpClient *http.Client
	slots      []*SlotState

	// Counters (atomic)
	l1Hits         atomic.Int64
	l2Hits         atomic.Int64
	l3Restores     atomic.Int64
	coldMisses     atomic.Int64
	savesOK        atomic.Int64
	savesBG        atomic.Int64
	savesFailed    atomic.Int64
	restoresFailed atomic.Int64
	evictions      atomic.Int64
	savedBytes     atomic.Int64
	restoredBytes  atomic.Int64
	saveTimeUs     atomic.Int64
	restoreTimeUs  atomic.Int64

	// Track upstream instance restart detection via /slots id_task regression.
	lastKnownMaxTask atomic.Int64
}

func NewSlotScheduler(cfg Config, store *SnapshotStore, client *http.Client, numSlots int) *SlotScheduler {
	if numSlots < 1 {
		numSlots = 1
	}
	slots := make([]*SlotState, numSlots)
	for i := 0; i < numSlots; i++ {
		slots[i] = newSlotState(i)
	}
	return &SlotScheduler{
		cfg:        cfg,
		store:      store,
		ram:        NewRAMCacheTracker(cfg.SafeRAMBytes()),
		httpClient: client,
		slots:      slots,
	}
}

func (sc *SlotScheduler) NumSlots() int {
	return len(sc.slots)
}

type Lease struct {
	Slot         *SlotState
	LogicalID    string
	SessionKey   string
	PrefixHashes []string
	Tier         string // "l1_gpu", "l2_ram", "l3_nvme", "cold", "bypass"
	RestoreMs    float64
	SaveMs       float64
}

// AcquireAndPrepare selects the best slot for the incoming request, acquires its exclusive lock,
// persists any dirty outgoing session, and restores a deeper NVMe snapshot if beneficial.
func (sc *SlotScheduler) AcquireAndPrepare(ctx context.Context, id *RequestIdentity) (*Lease, error) {
	// Pick the best slot: prefer slot with deepest GPU match, else least recently saved/used (slot 0 for np=1).
	slot := sc.selectBestSlot(id)
	if err := slot.acquire(ctx); err != nil {
		return nil, err
	}

	// Cancel any pending background idle save while this slot is active.
	slot.mu.Lock()
	if slot.idleTimer != nil {
		slot.idleTimer.Stop()
		slot.idleTimer = nil
	}
	slot.idleGen++
	slot.mu.Unlock()

	if id.CachePromptFalse {
		return &Lease{
			Slot: slot,
			Tier: "bypass",
		}, nil
	}

	// Detect if upstream llama-server restarted since last request (if so, GPU L1 and RAM L2 are empty).
	sc.detectUpstreamRestart(ctx, slot)

	gpuDepth, sameGPU := matchGPUDepth(slot, id)
	nvmeMatch := sc.store.FindBestMatch(id.ExplicitSessionID, id.PrefixHashes)
	snapDepth := 0
	if nvmeMatch != nil {
		snapDepth = nvmeMatch.MatchDepth
	}

	lease := &Lease{
		Slot:         slot,
		SessionKey:   id.ExplicitSessionID,
		PrefixHashes: id.PrefixHashes,
	}

	// Case 1: GPU already has the best (or equal) state.
	if gpuDepth >= snapDepth && (sameGPU || gpuDepth > 0) {
		if sameGPU {
			sc.l1Hits.Add(1)
			lease.Tier = "l1_gpu"
			lease.LogicalID = slot.activeLogicalID
			return lease, nil
		}
		// Different session sharing only a shallow prefix (e.g. shared system prompt) already in GPU:
		// protect outgoing session before overwriting GPU slot, then reuse GPU prefix directly.
		if saveMs, err := sc.saveIfDirtyLocked(ctx, slot, false); err != nil {
			log.Printf("[kvswap] pre-evict save slot=%d failed: %v", slot.ID, err)
		} else {
			lease.SaveMs = saveMs
		}
		sc.recordOutgoingToRAM(slot)
		sc.coldMisses.Add(1)
		lease.Tier = "cold"
		lease.LogicalID = newShortID()
		return lease, nil
	}

	// Case 2: NVMe store has a strictly deeper/better snapshot than GPU L1.
	if nvmeMatch != nil && nvmeMatch.Snapshot != nil && snapDepth > gpuDepth {
		snap := nvmeMatch.Snapshot

		// Protect outgoing session if it differs and has unsaved progress.
		if slot.activeLogicalID != "" && slot.activeLogicalID != snap.ID {
			if saveMs, err := sc.saveIfDirtyLocked(ctx, slot, false); err != nil {
				log.Printf("[kvswap] pre-switch save slot=%d failed: %v", slot.ID, err)
			} else {
				lease.SaveMs = saveMs
			}
			sc.recordOutgoingToRAM(slot)
		}

		// Only skip NVMe restore via L2 RAM when the snapshot is small (<= RAMSkipMaxBytes)
		// and safely inside the conservative RAM watermark. Large multi-turn snapshots with
		// many hybrid checkpoints can exceed 3+ GiB and get evicted from -cram unexpectedly;
		// restoring them from NVMe/OS page cache takes ~0.3-0.6s vs 100s+ cold prefill.
		maxSkip := sc.cfg.RAMSkipMaxBytes()
		if maxSkip > 0 && snap.Bytes > 0 && snap.Bytes <= maxSkip && sc.ram.IsHot(snap.ID) {
			sc.l2Hits.Add(1)
			lease.Tier = "l2_ram"
			if isSameLineage(nvmeMatch) {
				lease.LogicalID = snap.ID
			} else {
				lease.LogicalID = newShortID()
			}
			return lease, nil
		}

		// Otherwise restore from NVMe into this slot.
		restoreMs, err := sc.restoreSlotLocked(ctx, slot, snap)
		if err != nil {
			sc.restoresFailed.Add(1)
			log.Printf("[kvswap] restore slot=%d file=%s failed (falling back to prefill): %v", slot.ID, snap.Filename, err)
			sc.coldMisses.Add(1)
			lease.Tier = "cold"
			lease.LogicalID = newShortID()
			return lease, nil
		}

		sc.l3Restores.Add(1)
		lease.Tier = "l3_nvme"
		lease.RestoreMs = restoreMs
		if isSameLineage(nvmeMatch) {
			lease.LogicalID = snap.ID
		} else {
			// Shallow prefix branch (e.g. new agent borrowing shared system prompt): keep original snapshot intact!
			lease.LogicalID = newShortID()
		}
		return lease, nil
	}

	// Case 3: Pure cold miss (no GPU match, no NVMe match).
	if slot.activeLogicalID != "" {
		if saveMs, err := sc.saveIfDirtyLocked(ctx, slot, false); err != nil {
			log.Printf("[kvswap] pre-cold save slot=%d failed: %v", slot.ID, err)
		} else {
			lease.SaveMs = saveMs
		}
		sc.recordOutgoingToRAM(slot)
	}
	sc.coldMisses.Add(1)
	lease.Tier = "cold"
	lease.LogicalID = newShortID()
	return lease, nil
}

// CompleteAndRelease updates active slot metadata, releases the slot lock, and arms
// a background idle auto-save if the session grew past configured thresholds.
func (sc *SlotScheduler) CompleteAndRelease(lease *Lease, totalTokens int, succeeded bool) {
	slot := lease.Slot
	defer slot.release()

	if lease.Tier == "bypass" || !succeeded {
		return
	}

	// If response didn't report token count (e.g. OpenAI stream without usage), query /slots quickly (~0.2ms).
	if totalTokens <= 0 {
		if n, taskID := sc.querySlotTokens(slot.ID); n > 0 {
			totalTokens = n
			if taskID > sc.lastKnownMaxTask.Load() {
				sc.lastKnownMaxTask.Store(taskID)
			}
		}
	}

	slot.mu.Lock()
	sameSession := slot.activeLogicalID == lease.LogicalID && lease.LogicalID != ""
	if !sameSession {
		slot.savedTokens = 0
		slot.savedBytes = 0
		slot.lastSaveAt = time.Time{}
	}
	slot.activeLogicalID = lease.LogicalID
	slot.activeSessionKey = lease.SessionKey
	slot.activePrefixHash = mergePrefixHashes(slot.activePrefixHash, lease.PrefixHashes, sameSession)
	if totalTokens > 0 {
		slot.activeTokens = totalTokens
	}

	// Arm background idle save if dirty and past cooldown.
	shouldBG := slot.activeLogicalID != "" &&
		slot.activeTokens >= sc.cfg.MinSaveTokens &&
		(slot.activeTokens-slot.savedTokens) >= sc.cfg.MinDeltaTokens &&
		(slot.lastSaveAt.IsZero() || time.Since(slot.lastSaveAt) >= sc.cfg.SaveCooldown)

	if shouldBG {
		gen := slot.idleGen
		delay := sc.cfg.IdleSaveDelay
		slot.idleTimer = time.AfterFunc(delay, func() {
			sc.runBackgroundSave(slot, gen)
		})
	}
	slot.mu.Unlock()
}

func (sc *SlotScheduler) runBackgroundSave(slot *SlotState, expectedGen uint64) {
	// Never block an incoming user request: tryAcquire only!
	if !slot.tryAcquire() {
		return
	}
	defer slot.release()

	slot.mu.Lock()
	if slot.idleGen != expectedGen {
		slot.mu.Unlock()
		return
	}
	slot.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), sc.cfg.SlotActionTimeout)
	defer cancel()
	if _, err := sc.saveIfDirtyLocked(ctx, slot, true); err != nil {
		log.Printf("[kvswap] background save slot=%d failed: %v", slot.ID, err)
	}
}

func (sc *SlotScheduler) selectBestSlot(id *RequestIdentity) *SlotState {
	if len(sc.slots) == 1 {
		return sc.slots[0]
	}
	best := sc.slots[0]
	bestDepth := -1
	for _, sl := range sc.slots {
		d, _ := matchGPUDepth(sl, id)
		if d > bestDepth {
			bestDepth = d
			best = sl
		}
	}
	return best
}

func matchGPUDepth(slot *SlotState, id *RequestIdentity) (int, bool) {
	slot.mu.Lock()
	defer slot.mu.Unlock()

	if slot.activeLogicalID == "" {
		return 0, false
	}
	if id.ExplicitSessionID != "" && slot.activeSessionKey != "" {
		if id.ExplicitSessionID == slot.activeSessionKey {
			return exactKeyDepth, true
		}
		return 0, false
	}
	if len(slot.activePrefixHash) == 0 || len(id.PrefixHashes) == 0 {
		return 0, false
	}

	// Build fast lookup of slot's active prefix hashes.
	activeSet := make(map[string]struct{}, len(slot.activePrefixHash))
	for _, h := range slot.activePrefixHash {
		activeSet[h] = struct{}{}
	}
	requiredDepth := requiredMatchDepth(slot.activePrefixHash)
	anchorIdx := requiredDepth - 1
	deepestAnchor := slot.activePrefixHash[anchorIdx]

	maxDepth := 0
	containsAnchor := false
	for i, h := range id.PrefixHashes {
		if _, ok := activeSet[h]; ok {
			maxDepth = i + 1
			if h == deepestAnchor {
				containsAnchor = true
			}
		}
	}
	// Continuation of the same session if request includes the slot's anchor hash
	// or shares >= requiredDepth prefix levels (tolerating ephemeral last-turn edits
	// such as Claude Code's moving <system-reminder> blocks).
	sameSession := containsAnchor || (requiredDepth >= 2 && maxDepth >= requiredDepth)
	return maxDepth, sameSession
}

func requiredMatchDepth(prefixes []string) int {
	n := len(prefixes)
	if n <= 1 {
		return n
	}
	if strings.HasPrefix(prefixes[n-1], "pfull:") {
		return n - 1
	}
	// For chats with >= 3 hashes (system/tools + >=2 messages), matching all but
	// the volatile final message (n-1, at least 2) uniquely identifies the lineage
	// while never colliding with a new subagent that only shares system+tools (depth 1).
	if n >= 3 {
		return n - 1
	}
	return n
}

func isSameLineage(m *MatchResult) bool {
	if m == nil || m.Snapshot == nil {
		return false
	}
	if m.ExactKeyHit {
		return true
	}
	req := requiredMatchDepth(m.Snapshot.PrefixHashes)
	if req == 0 {
		return false
	}
	return m.MatchDepth >= req
}

func mergePrefixHashes(prev, cur []string, sameSession bool) []string {
	if !sameSession || len(prev) == 0 {
		return append([]string(nil), cur...)
	}
	if len(cur) >= len(prev) {
		return append([]string(nil), cur...)
	}
	return append([]string(nil), prev...)
}

func (sc *SlotScheduler) recordOutgoingToRAM(slot *SlotState) {
	slot.mu.Lock()
	lid := slot.activeLogicalID
	toks := slot.activeTokens
	sbytes := slot.savedBytes
	slot.mu.Unlock()
	if lid == "" || toks <= 0 {
		return
	}
	// Prefer exact measured snapshot bytes (captures hybrid checkpoint growth accurately);
	// otherwise fall back to a conservative 40 KiB/token estimate.
	est := sbytes
	if est <= 0 {
		est = int64(256*1024*1024) + int64(toks)*40960
	}
	sc.ram.MarkPresent(lid, est)
}

func (sc *SlotScheduler) detectUpstreamRestart(ctx context.Context, slot *SlotState) {
	slotsInfo, err := sc.fetchSlots(ctx)
	if err != nil {
		return
	}
	var curMaxTask int64
	var slotTokens int
	var slotTask int64
	var slotProcessing bool
	for _, si := range slotsInfo {
		if si.IDTask > curMaxTask {
			curMaxTask = si.IDTask
		}
		if si.ID == slot.ID {
			slotTokens = si.NPromptTokens
			slotTask = si.IDTask
			slotProcessing = si.IsProcessing
		}
	}
	slot.mu.Lock()
	hadActive := slot.activeTokens > 0
	slot.mu.Unlock()

	prevMax := sc.lastKnownMaxTask.Load()
	restarted := (prevMax > 0 && curMaxTask < prevMax && slotTokens == 0) ||
		(hadActive && !slotProcessing && slotTokens == 0 && slotTask <= 0)
	if restarted {
		log.Printf("[kvswap] detected upstream restart (id_task %d -> %d); invalidating L1 GPU & L2 RAM state", prevMax, curMaxTask)
		sc.lastKnownMaxTask.Store(curMaxTask)
		sc.ram.Clear()
		for _, sl := range sc.slots {
			sl.mu.Lock()
			sl.activeLogicalID = ""
			sl.activeSessionKey = ""
			sl.activePrefixHash = nil
			sl.activeTokens = 0
			sl.savedTokens = 0
			sl.mu.Unlock()
		}
	} else if curMaxTask > prevMax {
		sc.lastKnownMaxTask.Store(curMaxTask)
	}
}

type slotSaveResp struct {
	IDSlot   int    `json:"id_slot"`
	Filename string `json:"filename"`
	NSaved   int    `json:"n_saved"`
	NWritten int64  `json:"n_written"`
	Timings  struct {
		SaveMs float64 `json:"save_ms"`
	} `json:"timings"`
}

type slotRestoreResp struct {
	IDSlot    int    `json:"id_slot"`
	Filename  string `json:"filename"`
	NRestored int    `json:"n_restored"`
	NRead     int64  `json:"n_read"`
	Timings   struct {
		RestoreMs float64 `json:"restore_ms"`
	} `json:"timings"`
}

func (sc *SlotScheduler) saveIfDirtyLocked(ctx context.Context, slot *SlotState, background bool) (float64, error) {
	slot.mu.Lock()
	lid := slot.activeLogicalID
	skey := slot.activeSessionKey
	phashes := append([]string(nil), slot.activePrefixHash...)
	activeToks := slot.activeTokens
	savedToks := slot.savedTokens
	slot.mu.Unlock()

	if lid == "" || activeToks < sc.cfg.MinSaveTokens || (activeToks-savedToks) < sc.cfg.MinDeltaTokens {
		return 0, nil
	}

	lid, filename, ver := sc.store.AllocateFilename(lid)
	t0 := time.Now()
	body, _ := json.Marshal(map[string]string{"filename": filename})
	url := fmt.Sprintf("%s/slots/%d?action=save", strings.TrimRight(sc.cfg.UpstreamURL, "/"), slot.ID)

	reqCtx, cancel := context.WithTimeout(ctx, sc.cfg.SlotActionTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		sc.savesFailed.Add(1)
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := sc.httpClient.Do(req)
	if err != nil {
		sc.savesFailed.Add(1)
		return 0, err
	}
	defer resp.Body.Close()
	respBytes, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		sc.savesFailed.Add(1)
		return 0, fmt.Errorf("slot save HTTP %d: %s", resp.StatusCode, string(respBytes))
	}

	var sr slotSaveResp
	if err := json.Unmarshal(respBytes, &sr); err != nil {
		sc.savesFailed.Add(1)
		return 0, fmt.Errorf("decode slot save resp: %w", err)
	}
	if sr.NWritten <= 0 || sr.NSaved <= 0 {
		sc.savesFailed.Add(1)
		return 0, fmt.Errorf("empty save result: %s", string(respBytes))
	}

	pinned := sc.activePinnedIDs()
	snap := &Snapshot{
		ID:           lid,
		SessionKey:   skey,
		PrefixHashes: phashes,
		Filename:     filename,
		Tokens:       sr.NSaved,
		Bytes:        sr.NWritten,
		Version:      ver,
	}
	evicted, err := sc.store.CommitSave(snap, pinned)
	if err != nil {
		sc.savesFailed.Add(1)
		return 0, err
	}

	elapsedMs := float64(time.Since(t0).Microseconds()) / 1000.0
	sc.savesOK.Add(1)
	if background {
		sc.savesBG.Add(1)
	}
	if len(evicted) > 0 {
		sc.evictions.Add(int64(len(evicted)))
	}
	sc.savedBytes.Add(sr.NWritten)
	sc.saveTimeUs.Add(time.Since(t0).Microseconds())

	slot.mu.Lock()
	if slot.activeLogicalID == lid {
		slot.savedTokens = sr.NSaved
		slot.savedBytes = sr.NWritten
		slot.activeTokens = sr.NSaved
		slot.lastSaveAt = time.Now()
	}
	slot.mu.Unlock()

	log.Printf("[kvswap] saved slot=%d id=%s tokens=%d bytes=%.1fMiB ms=%.1f bg=%v evicted=%d",
		slot.ID, lid, sr.NSaved, float64(sr.NWritten)/(1024*1024), elapsedMs, background, len(evicted))
	return elapsedMs, nil
}

func (sc *SlotScheduler) restoreSlotLocked(ctx context.Context, slot *SlotState, snap *Snapshot) (float64, error) {
	t0 := time.Now()
	body, _ := json.Marshal(map[string]string{"filename": snap.Filename})
	url := fmt.Sprintf("%s/slots/%d?action=restore", strings.TrimRight(sc.cfg.UpstreamURL, "/"), slot.ID)

	reqCtx, cancel := context.WithTimeout(ctx, sc.cfg.SlotActionTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := sc.httpClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	respBytes, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		// If the snapshot file is invalid/corrupted on disk, evict its index entry so we don't fail repeatedly.
		if resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusNotFound {
			sc.store.DeleteByID(snap.ID)
		}
		return 0, fmt.Errorf("slot restore HTTP %d: %s", resp.StatusCode, string(respBytes))
	}

	var rr slotRestoreResp
	if err := json.Unmarshal(respBytes, &rr); err != nil {
		return 0, fmt.Errorf("decode slot restore resp: %w", err)
	}

	elapsedMs := float64(time.Since(t0).Microseconds()) / 1000.0
	sc.restoredBytes.Add(rr.NRead)
	sc.restoreTimeUs.Add(time.Since(t0).Microseconds())
	sc.store.TouchRestore(snap.ID)

	slot.mu.Lock()
	slot.activeLogicalID = snap.ID
	slot.activeSessionKey = snap.SessionKey
	slot.activePrefixHash = append([]string(nil), snap.PrefixHashes...)
	slot.activeTokens = rr.NRestored
	slot.savedTokens = rr.NRestored
	slot.savedBytes = rr.NRead
	slot.lastSaveAt = time.Now()
	slot.mu.Unlock()

	log.Printf("[kvswap] restored slot=%d id=%s file=%s tokens=%d bytes=%.1fMiB ms=%.1f",
		slot.ID, snap.ID, snap.Filename, rr.NRestored, float64(rr.NRead)/(1024*1024), elapsedMs)
	return elapsedMs, nil
}

type upstreamSlotInfo struct {
	ID            int   `json:"id"`
	IDTask        int64 `json:"id_task"`
	IsProcessing  bool  `json:"is_processing"`
	NPromptTokens int   `json:"n_prompt_tokens"`
	NCtx          int   `json:"n_ctx"`
}

func (sc *SlotScheduler) fetchSlots(ctx context.Context) ([]upstreamSlotInfo, error) {
	reqCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	url := strings.TrimRight(sc.cfg.UpstreamURL, "/") + "/slots"
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	resp, err := sc.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET /slots HTTP %d", resp.StatusCode)
	}
	var out []upstreamSlotInfo
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	return out, nil
}

func (sc *SlotScheduler) querySlotTokens(slotID int) (int, int64) {
	slots, err := sc.fetchSlots(context.Background())
	if err != nil {
		return 0, 0
	}
	for _, s := range slots {
		if s.ID == slotID {
			return s.NPromptTokens, s.IDTask
		}
	}
	return 0, 0
}

func (sc *SlotScheduler) activePinnedIDs() map[string]struct{} {
	pinned := make(map[string]struct{}, len(sc.slots))
	for _, sl := range sc.slots {
		sl.mu.Lock()
		if sl.activeLogicalID != "" {
			pinned[sl.activeLogicalID] = struct{}{}
		}
		sl.mu.Unlock()
	}
	return pinned
}

func (sc *SlotScheduler) Stats() SchedulerStats {
	saves := sc.savesOK.Load()
	restores := sc.l3Restores.Load()
	avgSave := 0.0
	if saves > 0 {
		avgSave = float64(sc.saveTimeUs.Load()) / 1000.0 / float64(saves)
	}
	avgRestore := 0.0
	if restores > 0 {
		avgRestore = float64(sc.restoreTimeUs.Load()) / 1000.0 / float64(restores)
	}
	return SchedulerStats{
		L1GPUHits:         sc.l1Hits.Load(),
		L2RAMHits:         sc.l2Hits.Load(),
		L3NVMeRestores:    restores,
		ColdMisses:        sc.coldMisses.Load(),
		SavesOK:           saves,
		SavesBackground:   sc.savesBG.Load(),
		SavesFailed:       sc.savesFailed.Load(),
		RestoresFailed:    sc.restoresFailed.Load(),
		Evictions:         sc.evictions.Load(),
		TotalSavedBytes:   sc.savedBytes.Load(),
		TotalRestoredByte: sc.restoredBytes.Load(),
		AvgSaveMs:         avgSave,
		AvgRestoreMs:      avgRestore,
	}
}

type SlotSnapshotView struct {
	ID               int    `json:"id"`
	ActiveLogicalID  string `json:"active_logical_id"`
	ActiveSessionKey string `json:"active_session_key,omitempty"`
	ActiveTokens     int    `json:"active_tokens"`
	SavedTokens      int    `json:"saved_tokens"`
	PrefixDepth      int    `json:"prefix_depth"`
}

func (sc *SlotScheduler) SlotViews() []SlotSnapshotView {
	out := make([]SlotSnapshotView, len(sc.slots))
	for i, sl := range sc.slots {
		sl.mu.Lock()
		out[i] = SlotSnapshotView{
			ID:               sl.ID,
			ActiveLogicalID:  sl.activeLogicalID,
			ActiveSessionKey: sl.activeSessionKey,
			ActiveTokens:     sl.activeTokens,
			SavedTokens:      sl.savedTokens,
			PrefixDepth:      len(sl.activePrefixHash),
		}
		sl.mu.Unlock()
	}
	return out
}
