package towers

import (
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestVideoFrameCap_sameOnBothSides: the request parser's frame cap is the preprocessors' own.
func TestVideoFrameCap_sameOnBothSides(t *testing.T) {
	if media.MaxVideoFrames != multimodal.MaxVideoFrames {
		t.Errorf("media.MaxVideoFrames %d, multimodal.MaxVideoFrames %d", media.MaxVideoFrames, multimodal.MaxVideoFrames)
	}
}

type fakeVideoTower struct{ img, vid int }

func (f fakeVideoTower) Family() string { return "fake" }
func (f fakeVideoTower) Kind() string   { return "qwen" }
func (f fakeVideoTower) ImageTok() int  { return f.img }
func (f fakeVideoTower) Close()         {}
func (f fakeVideoTower) Prep(int, media.ImageRef) (ImagePrep, error) {
	return ImagePrep{}, nil
}
func (f fakeVideoTower) VideoTok() int { return f.vid }
func (f fakeVideoTower) PrepVideo(int, media.Video) (ImagePrep, error) {
	return ImagePrep{}, nil
}

// TestMediaRuns_imagesAndVideos: a tower that takes video finds both tokens' runs, in prompt order; one whose video token
// is unset (0) finds only images, even where id 0 appears.
func TestMediaRuns_imagesAndVideos(t *testing.T) {
	ids := []int{1, 9, 9, 2, 8, 8, 8, 3, 9, 4, 0, 0}
	runs := mediaRuns(ids, fakeVideoTower{img: 9, vid: 8})
	want := [][2]int{{1, 2}, {4, 3}, {8, 1}}
	if len(runs) != len(want) {
		t.Fatalf("runs %v, want %v", runs, want)
	}
	for i := range want {
		if runs[i] != want[i] {
			t.Fatalf("runs %v, want %v", runs, want)
		}
	}
	if runs := mediaRuns(ids, fakeVideoTower{img: 9}); len(runs) != 2 {
		t.Errorf("no video token: runs %v, want the two image runs", runs)
	}
}

// TestImageSpans_video: a video prep's span carries its video mark and time step through to the decoder's span.
func TestImageSpans_video(t *testing.T) {
	preps := []ImagePrep{{N: 2, Grid: [3]int{1, 2, 4}}, {N: 6, Grid: [3]int{3, 2, 4}, Video: true, TimeStep: 4}}
	spans, grids, err := ImageSpans([][2]int{{1, 2}, {5, 6}}, preps, "qwen")
	if err != nil {
		t.Fatal(err)
	}
	if spans[0].Video || !spans[1].Video || spans[1].TimeStep != 4 || grids[1] != preps[1].Grid {
		t.Errorf("spans %+v grids %v", spans, grids)
	}
}

// TestAssemble_videoRefusedByAnImageOnlyTower: a video sent to a tower that takes none is a clear error, before any
// prompt is rendered.
func TestAssemble_videoRefusedByAnImageOnlyTower(t *testing.T) {
	v := &media.Video{Frames: [][]byte{{1}}, FPS: 2}
	for _, tw := range []VisionTower{&Gemma3Vision{}, fakeVideoTower{img: 9}} {
		_, err := AssembleImagesPrompt(ImagesPromptArgs{Vision: tw, Imgs: []media.ImageRef{{Video: v}}})
		if err == nil || !strings.Contains(err.Error(), "does not take video") {
			t.Errorf("%T: err %v, want a refusal naming video", tw, err)
		}
	}
}

// TestImageSpans_qwen3Video: a Qwen3-VL video prep is one span per frame group, each marked video and given a t = 1
// grid of the clip's size, beside an image's single span.
func TestImageSpans_qwen3Video(t *testing.T) {
	preps := []ImagePrep{{N: 2, Grid: [3]int{1, 2, 4}}, {N: 12, RunLens: []int{6, 6}, Grid: [3]int{2, 4, 6}, Video: true}}
	spans, grids, err := ImageSpans([][2]int{{1, 2}, {6, 6}, {15, 6}}, preps, "qwen")
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 3 || len(grids) != 3 {
		t.Fatalf("%d spans and %d grids, want 3 and 3", len(spans), len(grids))
	}
	for i, want := range [][3]int{{1, 2, 4}, {1, 4, 6}, {1, 4, 6}} {
		if grids[i] != want || spans[i].Video != (i > 0) {
			t.Errorf("span %d: %+v grid %v, want video %v grid %v", i, spans[i], grids[i], i > 0, want)
		}
	}
}
