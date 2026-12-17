- **Images: WebP and GIF input.** Every image path (serve's chat image parts and image embeddings, and each vision family's
  preprocessing) now takes WebP and GIF as well as PNG and JPEG; a GIF contributes its first frame only. The pixel-area
  limit is read from the WebP or GIF header and checked before decoding, as it already was for PNG and JPEG. An image in
  any other format is refused with an error naming the four accepted ones. New dependency: `golang.org/x/image` v0.45.0
  (BSD-3-Clause), for the WebP decoder.
