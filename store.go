package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

type Snapshot struct {
	ID                string    `json:"id"`
	SessionKey        string    `json:"session_key,omitempty"`
	PrefixHashes      []string  `json:"prefix_hashes,omitempty"`
	Filename          string    `json:"filename"`
	Tokens            int       `json:"tokens"`
	Bytes             int64     `json:"bytes"`
	ConfigFingerprint string    `json:"config_fingerprint"`
	CreatedAt         time.Time `json:"created_at"`
	LastUsedAt        time.Time `json:"last_used_at"`
	RestoreCount      int64     `json:"restore_count"`
	Version           int64     `json:"version"`
}

type indexFile struct {
	ConfigFingerprint string      `json:"config_fingerprint"`
	Snapshots         []*Snapshot `json:"snapshots"`
}

type MatchResult struct {
	Snapshot    *Snapshot
	MatchDepth  int  // 1-based depth into PrefixHashes; math.MaxInt/2 for exact SessionKey match
	ExactKeyHit bool
}

const exactKeyDepth = 1_000_000

type SnapshotStore struct {
	mu                sync.RWMutex
	cacheDir          string
	maxBytes          int64
	configFingerprint string
	byID              map[string]*Snapshot
	bySessionKey      map[string]*Snapshot
	// prefixHash -> snapshot IDs (small slice; usually 1-4 entries)
	byPrefix   map[string]map[string]struct{}
	totalBytes int64
}

func NewSnapshotStore(cacheDir string, maxBytes int64, configFingerprint string) (*SnapshotStore, error) {
	s := &SnapshotStore{
		cacheDir:          cacheDir,
		maxBytes:          maxBytes,
		configFingerprint: configFingerprint,
		byID:              make(map[string]*Snapshot),
		bySessionKey:      make(map[string]*Snapshot),
		byPrefix:          make(map[string]map[string]struct{}),
	}
	if err := s.load(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *SnapshotStore) indexPath() string {
	return filepath.Join(s.cacheDir, "kvswap_index.json")
}

func (s *SnapshotStore) load() error {
	data, err := os.ReadFile(s.indexPath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("read index: %w", err)
	}
	var idx indexFile
	if err := json.Unmarshal(data, &idx); err != nil {
		// Corrupted index: start fresh rather than blocking server startup.
		return nil
	}

	validFiles := make(map[string]struct{}, len(idx.Snapshots))
	dirty := false
	for _, snap := range idx.Snapshots {
		if snap == nil || snap.Filename == "" || snap.ConfigFingerprint != s.configFingerprint {
			dirty = true
			continue
		}
		full := filepath.Join(s.cacheDir, snap.Filename)
		st, err := os.Stat(full)
		if err != nil || st.Size() != snap.Bytes || st.Size() <= 0 {
			dirty = true
			continue
		}
		s.addLocked(snap)
		validFiles[snap.Filename] = struct{}{}
	}

	// Clean orphaned kvswap_*.bin files left by crashes or fingerprint changes.
	entries, err := os.ReadDir(s.cacheDir)
	if err == nil {
		for _, ent := range entries {
			name := ent.Name()
			if !ent.IsDir() && strings.HasPrefix(name, "kvswap_") && strings.HasSuffix(name, ".bin") {
				if _, ok := validFiles[name]; !ok {
					_ = os.Remove(filepath.Join(s.cacheDir, name))
				}
			}
		}
	}

	if dirty {
		_ = s.persistLocked()
	}
	return nil
}

func (s *SnapshotStore) addLocked(snap *Snapshot) {
	s.byID[snap.ID] = snap
	if snap.SessionKey != "" {
		s.bySessionKey[snap.SessionKey] = snap
	}
	for _, ph := range snap.PrefixHashes {
		m := s.byPrefix[ph]
		if m == nil {
			m = make(map[string]struct{}, 2)
			s.byPrefix[ph] = m
		}
		m[snap.ID] = struct{}{}
	}
	s.totalBytes += snap.Bytes
}

func (s *SnapshotStore) removeLocked(snap *Snapshot) {
	delete(s.byID, snap.ID)
	if snap.SessionKey != "" {
		if cur, ok := s.bySessionKey[snap.SessionKey]; ok && cur.ID == snap.ID {
			delete(s.bySessionKey, snap.SessionKey)
		}
	}
	for _, ph := range snap.PrefixHashes {
		if m := s.byPrefix[ph]; m != nil {
			delete(m, snap.ID)
			if len(m) == 0 {
				delete(s.byPrefix, ph)
			}
		}
	}
	s.totalBytes -= snap.Bytes
	if s.totalBytes < 0 {
		s.totalBytes = 0
	}
}

func (s *SnapshotStore) persistLocked() error {
	snaps := make([]*Snapshot, 0, len(s.byID))
	for _, snap := range s.byID {
		snaps = append(snaps, snap)
	}
	sort.Slice(snaps, func(i, j int) bool {
		return snaps[i].LastUsedAt.After(snaps[j].LastUsedAt)
	})
	payload, err := json.MarshalIndent(indexFile{
		ConfigFingerprint: s.configFingerprint,
		Snapshots:         snaps,
	}, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.indexPath() + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(payload); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, s.indexPath())
}

// FindBestMatch locates the strongest snapshot candidate for the incoming request.
func (s *SnapshotStore) FindBestMatch(sessionKey string, prefixHashes []string) *MatchResult {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if sessionKey != "" {
		if snap, ok := s.bySessionKey[sessionKey]; ok {
			return &MatchResult{
				Snapshot:    cloneSnapshot(snap),
				MatchDepth:  exactKeyDepth,
				ExactKeyHit: true,
			}
		}
	}

	// Scan from deepest prefix hash to shallowest for longest prefix match.
	for i := len(prefixHashes) - 1; i >= 0; i-- {
		ids := s.byPrefix[prefixHashes[i]]
		if len(ids) == 0 {
			continue
		}
		var best *Snapshot
		for id := range ids {
			cand := s.byID[id]
			if cand == nil {
				continue
			}
			if best == nil ||
				cand.Tokens > best.Tokens ||
				(cand.Tokens == best.Tokens && cand.LastUsedAt.After(best.LastUsedAt)) {
				best = cand
			}
		}
		if best != nil {
			return &MatchResult{
				Snapshot:   cloneSnapshot(best),
				MatchDepth: i + 1,
			}
		}
	}
	return nil
}

// AllocateFilename returns a new versioned filename inside cacheDir for a logical snapshot ID.
func (s *SnapshotStore) AllocateFilename(logicalID string) (string, string, int64) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if logicalID == "" {
		logicalID = newShortID()
	}
	var ver int64 = 1
	if existing, ok := s.byID[logicalID]; ok {
		ver = existing.Version + 1
	}
	fpShort := s.configFingerprint
	if len(fpShort) > 8 {
		fpShort = fpShort[:8]
	}
	name := fmt.Sprintf("kvswap_%s_%s_v%d.bin", fpShort, logicalID, ver)
	return logicalID, name, ver
}

// CommitSave records a verified on-disk snapshot, removes any superseded file for the same ID,
// and evicts LRU entries if totalBytes exceeds maxBytes.
func (s *SnapshotStore) CommitSave(snap *Snapshot, pinnedIDs map[string]struct{}) ([]string, error) {
	full := filepath.Join(s.cacheDir, snap.Filename)
	st, err := os.Stat(full)
	if err != nil {
		return nil, fmt.Errorf("stat saved snapshot: %w", err)
	}
	if st.Size() != snap.Bytes || st.Size() <= 0 {
		_ = os.Remove(full)
		return nil, fmt.Errorf("snapshot size mismatch: disk=%d reported=%d", st.Size(), snap.Bytes)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	var oldFilename string
	if prev, ok := s.byID[snap.ID]; ok {
		oldFilename = prev.Filename
		s.removeLocked(prev)
	}
	// If SessionKey previously pointed to another ID, supersede it too.
	if snap.SessionKey != "" {
		if prevKey, ok := s.bySessionKey[snap.SessionKey]; ok && prevKey.ID != snap.ID {
			if prevKey.Filename != "" && prevKey.Filename != snap.Filename {
				_ = os.Remove(filepath.Join(s.cacheDir, prevKey.Filename))
			}
			s.removeLocked(prevKey)
		}
	}

	now := time.Now()
	if snap.CreatedAt.IsZero() {
		snap.CreatedAt = now
	}
	snap.LastUsedAt = now
	snap.ConfigFingerprint = s.configFingerprint
	s.addLocked(snap)

	var evicted []string
	if s.maxBytes > 0 && s.totalBytes > s.maxBytes {
		candidates := make([]*Snapshot, 0, len(s.byID))
		for _, cur := range s.byID {
			if cur.ID == snap.ID {
				continue
			}
			if _, pinned := pinnedIDs[cur.ID]; pinned {
				continue
			}
			candidates = append(candidates, cur)
		}
		sort.Slice(candidates, func(i, j int) bool {
			return candidates[i].LastUsedAt.Before(candidates[j].LastUsedAt)
		})
		for _, victim := range candidates {
			if s.totalBytes <= s.maxBytes {
				break
			}
			s.removeLocked(victim)
			_ = os.Remove(filepath.Join(s.cacheDir, victim.Filename))
			evicted = append(evicted, victim.Filename)
		}
	}

	if err := s.persistLocked(); err != nil {
		return evicted, err
	}
	if oldFilename != "" && oldFilename != snap.Filename {
		_ = os.Remove(filepath.Join(s.cacheDir, oldFilename))
	}
	return evicted, nil
}

func (s *SnapshotStore) TouchRestore(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if snap, ok := s.byID[id]; ok {
		snap.LastUsedAt = time.Now()
		snap.RestoreCount++
		_ = s.persistLocked()
	}
}

func (s *SnapshotStore) DeleteByID(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if snap, ok := s.byID[id]; ok {
		s.removeLocked(snap)
		_ = os.Remove(filepath.Join(s.cacheDir, snap.Filename))
		_ = s.persistLocked()
	}
}

func (s *SnapshotStore) List() ([]*Snapshot, int64) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]*Snapshot, 0, len(s.byID))
	for _, snap := range s.byID {
		out = append(out, cloneSnapshot(snap))
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].LastUsedAt.After(out[j].LastUsedAt)
	})
	return out, s.totalBytes
}

func (s *SnapshotStore) TotalBytes() int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.totalBytes
}

func cloneSnapshot(src *Snapshot) *Snapshot {
	if src == nil {
		return nil
	}
	cp := *src
	if len(src.PrefixHashes) > 0 {
		cp.PrefixHashes = append([]string(nil), src.PrefixHashes...)
	}
	return &cp
}

func newShortID() string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}
