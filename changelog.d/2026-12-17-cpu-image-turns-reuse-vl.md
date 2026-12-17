- **More image models reuse their prefix on the CPU.** Gemma 3, Pixtral (Ministral 3) and LFM2-VL image turns now run on a
  cached session too, as the Qwen ones do: a resend or a later turn reuses the rows through each image whose content it
  holds, and runs the vision tower only for an image past them. LFM2-VL keeps no copy of its conv windows, so it reuses only
  a turn that extends the last one. Gemma 4 image turns are unchanged.
