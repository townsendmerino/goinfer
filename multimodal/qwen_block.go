package multimodal

import "strings"

// Qwen2.5-VL image-block sentinels. An image is rendered into the prompt as
// VisionStart + n × ImagePad + VisionEnd; the tokenizer maps ImagePad to the
// image_token_id (151655) run that the decoder's embed-by-vector seam
// (decoder.GenerateQwenVL / prefillLogitsQwenVL) replaces with the ViT+merger
// features. n = grid_h*grid_w / spatial_merge_size² for one image. Shared so the
// placeholder is assembled identically wherever a Qwen image turn is built.
const (
	QwenImagePad    = "<|image_pad|>"
	QwenVideoPad    = "<|video_pad|>"
	QwenVisionStart = "<|vision_start|>"
	QwenVisionEnd   = "<|vision_end|>"
)

// QwenImageBlock returns the placeholder string for one image: the vision-start/end
// sentinels wrapping n image-pad placeholders (n = merged-patch count). The caller
// renders this inside a user turn; the tokenizer turns the pad run into
// image-token ids that the embed-by-vector forward overrides.
func QwenImageBlock(n int) string {
	return QwenVisionStart + strings.Repeat(QwenImagePad, n) + QwenVisionEnd
}

// QwenMergedTokens returns the number of decoder image tokens (merged patches) for
// a grid (t,h,w in patch units) at the given spatial_merge_size — t*h*w / merge².
func QwenMergedTokens(grid [3]int, merge int) int {
	return grid[0] * (grid[1] / merge) * (grid[2] / merge)
}

// QwenVideoBlock is QwenImageBlock for a video: n video-pad placeholders (n = the video's merged-patch count over all
// its frame groups) inside one pair of vision sentinels, as Qwen2.5-VL's chat template and processor write a video.
func QwenVideoBlock(n int) string {
	return QwenVisionStart + strings.Repeat(QwenVideoPad, n) + QwenVisionEnd
}

// QwenVideoTimeStep is the m-RoPE temporal step between a Qwen2.5-VL video's frame groups, as transformers computes it:
// tokens_per_second × int(temporal_patch_size / fps). The int truncates, as transformers' does, so above
// temporal_patch_size frames per second every group shares one temporal position.
func QwenVideoTimeStep(tokensPerSecond, temporalPatch int, fps float64) int {
	return tokensPerSecond * int(float64(temporalPatch)/fps)
}
