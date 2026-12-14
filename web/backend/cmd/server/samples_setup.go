package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/FarhanRzl/alumada-web/internal/media"
	"github.com/FarhanRzl/alumada-web/internal/samples"
)

// jsonUnmarshal dipisah agar berkas main tidak penuh impor langsung.
func jsonUnmarshal(raw []byte, v any) error { return json.Unmarshal(raw, v) }

// ensureSamples membuat ulang thumbnail klip galeri yang belum ada.
// Video contoh sendiri tidak dibuat di sini — berkas video harus ikut repo
// (lihat PRD §8: klip dibuat sendiri, bukan diunduh), dan kalau hilang, galeri
// tetap terbuka dengan pesan, bukan crash.
func ensureSamples(store *samples.Store) error {
	items, err := store.List()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(store.ThumbDir(), 0o755); err != nil {
		return err
	}
	missing := 0
	for _, it := range items {
		vp := store.VideoPath(it)
		if _, err := os.Stat(vp); err != nil {
			log.Printf("klip contoh %s (%s) tidak ada di disk", it.ID, it.FileName)
			missing++
			continue
		}
		tp := filepath.Join(store.ThumbDir(), it.ID+".jpg")
		if _, err := os.Stat(tp); err == nil {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 20*1e9)
		err := media.Thumbnail(ctx, vp, min(it.Duration/2, it.Duration-0.2), tp)
		cancel()
		if err != nil {
			log.Printf("thumbnail %s: %v", it.ID, err)
			missing++
		}
	}
	if missing > 0 {
		return fmt.Errorf("%d klip contoh kehilangan video/thumbnail", missing)
	}
	return nil
}
