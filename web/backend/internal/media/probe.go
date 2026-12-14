// Package media membaca metadata video lewat ffprobe dan menjaga aturan unggah.
//
// Sengaja tidak memakai library Go untuk membaca video: ffprobe sudah jadi
// sumber kebenaran yang sama dengan pipeline mpstick di sisi Python, jadi
// durasi yang dilaporkan web sama dengan durasi yang dilihat model.
package media

import (
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Info adalah metadata video yang dibutuhkan antarmuka dan model.
type Info struct {
	Duration float64 `json:"duration"`
	FPS      float64 `json:"fps"`
	Width    int     `json:"width"`
	Height   int     `json:"height"`
	Codec    string  `json:"codec"`
	HasVideo bool    `json:"has_video"`
}

// Pembatas unggahan. Angka ini bukan selera: 100 MB adalah batas yang masih
// bisa diproses mock dalam hitungan detik, dan 180 detik adalah batas di mana
// timeline masih bisa dibaca manusia dalam satu layar.
const (
	MaxUploadBytes = 100 << 20
	MaxDuration    = 180.0
	MinDuration    = 4.0
)

// VideoExt adalah ekstensi yang mungkin berisi video. Ini hanya saringan
// pertama; keputusan akhir selalu dari ffprobe.
var VideoExt = map[string]bool{
	".mp4": true, ".m4v": true, ".mov": true, ".mkv": true, ".webm": true,
	".avi": true, ".ts": true, ".flv": true, ".wmv": true, ".m2ts": true,
	".3gp": true, ".ogv": true,
}

var ratioRe = regexp.MustCompile(`^(\d+)/(\d+)$`)

// Probe membaca metadata. FFProbePath bisa ditimpa lewat flag -ffprobe.
func Probe(ctx context.Context, path string) (Info, error) {
	ffprobe := FFProbePath
	cctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	cmd := exec.CommandContext(cctx, ffprobe,
		"-v", "error",
		"-show_entries", "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate",
		"-show_entries", "format=duration",
		"-of", "json",
		path,
	)
	out, err := cmd.Output()
	if err != nil {
		if cctx.Err() != nil {
			return Info{}, fmt.Errorf("ffprobe timeout setelah 20s")
		}
		return Info{}, fmt.Errorf("file tidak bisa dibaca sebagai video")
	}

	var raw struct {
		Streams []struct {
			CodecType    string `json:"codec_type"`
			CodecName    string `json:"codec_name"`
			Width        int    `json:"width"`
			Height       int    `json:"height"`
			AvgFrameRate string `json:"avg_frame_rate"`
			RFrameRate   string `json:"r_frame_rate"`
		} `json:"streams"`
		Format struct {
			Duration string `json:"duration"`
		} `json:"format"`
	}
	if err := json.Unmarshal(out, &raw); err != nil {
		return Info{}, fmt.Errorf("metadata ffprobe tidak terbaca")
	}

	var info Info
	for _, s := range raw.Streams {
		if s.CodecType != "video" {
			continue
		}
		info.HasVideo = true
		info.Codec = s.CodecName
		info.Width = s.Width
		info.Height = s.Height
		info.FPS = parseRate(s.AvgFrameRate)
		if info.FPS == 0 {
			info.FPS = parseRate(s.RFrameRate)
		}
		break
	}
	if !info.HasVideo {
		return Info{}, fmt.Errorf("file tidak berisi stream video")
	}
	info.Duration, _ = strconv.ParseFloat(raw.Format.Duration, 64)
	return info, nil
}

func parseRate(s string) float64 {
	if s == "" || s == "0/0" {
		return 0
	}
	if m := ratioRe.FindStringSubmatch(s); m != nil {
		num, _ := strconv.ParseFloat(m[1], 64)
		den, _ := strconv.ParseFloat(m[2], 64)
		if den == 0 {
			return 0
		}
		return num / den
	}
	v, _ := strconv.ParseFloat(s, 64)
	return v
}

// FFProbePath ditimpa dari main lewat flag.
var FFProbePath = "ffprobe"

// FFmpegPath ditimpa dari main lewat flag.
var FFmpegPath = "ffmpeg"

// Thumbnail mengambil satu frame pada posisi tertentu dan menulis PNG ke out.
// Dipakai galeri supaya kartu klip punya gambar, bukan kotak kosong.
func Thumbnail(ctx context.Context, videoPath string, atSeconds float64, out string) error {
	cctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cctx, FFmpegPath,
		"-y", "-v", "error",
		"-ss", strconv.FormatFloat(atSeconds, 'f', 3, 64),
		"-i", videoPath,
		"-frames:v", "1",
		"-vf", "scale=480:-2",
		out,
	)
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("thumbnail gagal dibuat: %w", err)
	}
	return nil
}

// SanitizeExt memastikan ekstensi aman dipakai sebagai nama file simpanan.
func SanitizeExt(name string) string {
	lower := strings.ToLower(name)
	for i := len(lower) - 1; i >= 0; i-- {
		if lower[i] == '.' {
			ext := lower[i:]
			if VideoExt[ext] {
				return ext
			}
			break
		}
	}
	return ".bin"
}
