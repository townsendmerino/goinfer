# IS-P49 results, 2026-12-18: Qwen3-ASR and Voxtral write their text on the GPU

Rules: `REGISTRATION.md` and its amendments. Box: RTX 2070 SUPER 8 GB (driver 620.70.06), Ryzen 9 5900XT, 62 GB. Builds: `a5ef6a542` for G2 to G4 and
G5's first run, `c5b0b0651` for the diagnosis, `2128d03d2` for G5's second and the split below, `f68c8e542` for "before the change". Checkpoints from local NVMe, greedy.
**Nothing here is a benchmark row.**

| gate | verdict | reading |
|---|---|---|
| G1 the turn reaches the resident | PASS | red before the change, green after; CUDA and WebGPU on tiny checkpoints, Metal compiled only |
| G2 last-row logits, cosine ≥ 0.99 and the same argmax | **FAIL** | argmax equal on 13 of 13. Cosine: Qwen3-ASR 0.980 to 0.991 (8 of 10 clips under), Voxtral 0.983 to 0.995 (2 of 3 under) |
| G3 Qwen3-ASR, 73 clips | PASS | WER 5.04% on CUDA, 5.04% on the CPU; 18 texts differ. The encoder was on the CPU in both arms (below) |
| G4 Voxtral, 73 clips | PASS | WER 3.57% on CUDA, 3.74% on the CPU; 16 texts differ. Loaded at default flags, no threshold changed |
| G5 the server | FAIL, then PASS | first run: 9 of 10 checks; the clip after a dropped stream prefilled on the CPU (19.37 s). Fixed (amendment 2); second run 10 of 10 (0.78 s) |

This build's CPU server repeated the recorded texts it was checked on (10 of 10, 2 of 2), so the record's CPU arm stood for both models.

**Decision, 2026-12-18: merged with G2 failed.** The maintainer took the change as it is, for its speed: G2's verdict stays FAIL, and the word error
rates of G3 and G4 are within their bars. The defaults are unchanged, so the int4 head's word errors below, where Qwen3-ASR's encoder fits on the GPU, are
a known and unsettled risk.

## G2's diagnosis

CPU against CUDA, last prompt row, lowest and mean cosine (`raw/diag.log`):

| checkpoint, settings | audio | text control |
|---|---|---|
| Qwen3-ASR, server defaults (int4 head) | 0.9800, 0.9861 | 0.9409, 0.9662 |
| Qwen3-ASR, the cited gates' options (int8 head) | 0.9901, 0.9935 | 0.9808, 0.9861 |
| Voxtral, server defaults (int8 head) | 0.9832, 0.9887 | 0.4192, 0.7394 |
| Voxtral, the cited gates' options (int8 head) | 0.9841, 0.9885 | 0.8501, 0.9002 |

By the registered reading the audio turn adds nothing text does not have, on both checkpoints. How far that goes:

- **Qwen3-ASR: it holds.** Text, through a path this change does not touch, differs more than audio. With the options the two cited image gates
  load with, every clip meets 0.99.
- **Voxtral: the control is too weak to say so.** A transcript where the audio belongs is a prompt the model was not made for: the CPU's int4 and
  f32 disagree on it as well (0.25 to 0.83). What stands for Voxtral is G4, and that CUDA's int4 is about as far from f32 (mean 0.969) as the CPU's
  (0.972). With the cited gates' options two of its three clips are still under 0.99.

## Found on the way: the int4 head on CUDA (exploratory, not registered)

At the default flags the KV pool leaves Qwen3-ASR's encoder no room on this card: its upload runs out of memory and the CPU encodes, as it did in
G3. With `--ctx 4096` it fits. Word errors of 1,150 (`encoder_split.py`, one pass each):

| encoder | head | decoder on the CPU | decoder on CUDA | clips worse / better on CUDA |
|---|---|---|---|---|
| CPU (defaults; G3) | int4 | 58 | 58 | 3 / 3 |
| CUDA (`--ctx 4096`) | int4 | 54 | **63** | 8 / 0 |
| CUDA (`--ctx 4096`) | int8 (`--embed-int4=false`) | 54 | 51 | 1 / 3 |

So where the encoder fits, the server's defaults read 0.78 points worse with the decoder on CUDA than on the CPU, over the 0.25 of G3, and an int8 head
removes it. The logits agree: against f32 on audio, CUDA and the CPU are equally far with an int8 head (mean 0.958 and 0.959) and CUDA is farther
with an int4 one (0.946 against 0.953). The int4 head is the default below 1B parameters and is not part of this change. This is one
pass over 73 clips, looked at after the gates, so it names the likely cause and does not settle the size.

## Amendment 3: the int8 head as Qwen3-ASR's default on CUDA, 2026-12-18

Build `6d7f52d2e`, no head flag given (`raw/g3b.log`). **PASS on every condition,** so the default moves, for Qwen3-ASR on CUDA only.

| condition | reading |
|---|---|
| the cell counts: int8 head, encoder on the GPU, every request on the resident | yes (`--ctx 4096`) |
| word errors at most 0.25 points over the CPU path's 54 of 1,150 | 51, −0.26 points |
| the int8 head's GPU memory, at most 150 MiB over the int4 one's | 66 MiB (5,005 against 4,939 at `--ctx 4096` after one clip) |
| the default flags load and keep 4 KV slots | yes; the KV pool is 29,440 positions, against 29,696 with the int4 head |

As the registration says, the 51 repeats the run with the flag given by hand; it is not a second sample.

**One pass overstated the gain (added 2026-12-18).** With the int8 head, noise of relative size about 1e-5 on the encoder's output reads 56 to 59 errors over ten seeds, and the CPU
encoder reads 56, so 51 was a low draw and 51 against 63 is not the size of the gain (`docs/measurements/is-p52-asr-encoder-cuda-2026-12/RESULTS.md`, "The diagnosis"). The int4
head's 63 is one pass too, and was not repeated with noise. The default is unchanged.

Reported, not conditions:

- **Default flags, where the encoder runs on the CPU:** 56 errors, against 58 with the int4 head on either decoder.
- **`TestAudioTurn_realLogits` at cosine 0.99:** Qwen3-ASR with an int8 head on both sides is under on 1 clip of 10 (0.9893; the rest 0.9907 to 0.9940), where the int4
  head was under on 8, and the argmax is equal on all 10. Voxtral is unchanged, under on 2 of 3. **The test stays red for both, and its bar is unchanged.**
  The diagnosis above read all 10 at 0.99 with the cited gates' options, which also leave the server's other defaults out.

## Speed, exploratory

One pass over 481 s of audio against the 2026-12-17 record's two CUDA passes. Different sessions and flags (that record ran `--ctx 4096`).

| model | before | after |
|---|---|---|
| Qwen3-ASR, defaults (encoder on the CPU) | 197.2 s, 198.6 s | 111.8 s |
| Qwen3-ASR, `--ctx 4096` (encoder on the GPU) | 148.0 s (`f68c8e542`, same session) | 58.8 s |
| Voxtral | 1456.6 s, 1449.7 s | 145.8 s |

In what is left, the encoder is most of it: a clip whose encoding is cached takes 0.10 s on Qwen3-ASR, and Voxtral's encoder takes about 1.2 s a clip.

## Every text that differs, G3 and G4

`raw/wer.json` has all of them.

```text
qwen3-asr-0.6b: this build's CPU server repeats 10 of 10 recorded texts
  20/73 clips, 43 s
  40/73 clips, 65 s
  60/73 clips, 93 s
qwen3-asr-0.6b: WER cuda 5.04% (58), cpu 5.04% (58) of 1150 words, +0.00 points -> PASS; every request on the resident: True
  exploratory: 481.0 s of audio in 111.8 s, RTF 4.30; the record's cuda passes took [197.173, 198.599] s
  differs 1272-128104-0003
    cpu  language English<asr_text>He has grave doubts whether Sir Frederick Leighton's work is really Greek after all, and can discover in it but little of Rocky Ithaca.
    cuda language English<asr_text>He has grave doubts whether Sir Frederick Leighton's work is really Greek after all, and can discover in it but little of Rocky Ithica.
    ref  HE HAS GRAVE DOUBTS WHETHER SIR FREDERICK LEIGHTON'S WORK IS REALLY GREEK AFTER ALL AND CAN DISCOVER IN IT BUT LITTLE OF ROCKY ITHACA
  differs 1272-128104-0004
    cpu  language English<asr_text>Lennell's pictures are a sort of up guards on Adam paintings, and Mason's exquisite idles are as national as a jingo poem. Mister Burkitt Foster's landscapes smile at one much in the same way that Mister Carter used to flash his teeth. And Mister John Collier gives his sitter a cheerful slap on the back before he says like a shamper in a Turkish bath, next man.
    cuda language English<asr_text>Lennile's pictures are a sort of up guards on Adam paintings, and Mason's exquisite idles are as national as a jingo poem. Mister Burkitt Foster's landscapes smile at one much in the same way that Mister Carter used to flash his teeth. And Mister John Collier gives his sitter a cheerful slap on the back before he says, like a shampooer in a Turkish bath, next man.
    ref  LINNELL'S PICTURES ARE A SORT OF UP GUARDS AND AT EM PAINTINGS AND MASON'S EXQUISITE IDYLLS ARE AS NATIONAL AS A JINGO POEM MISTER BIRKET FOSTER'S LANDSCAPES SMILE AT ONE MUCH IN THE SAME WAY THAT MISTER CARKER USED TO FLASH HIS TEETH AND MISTER JOHN COLLIER GIVES HIS SITTER A CHEERFUL SLAP ON THE BACK BEFORE HE SAYS LIKE A SHAMPOOER IN A TURKISH BATH NEXT MAN
  differs 1272-128104-0007
    cpu  language English<asr_text>Painting, he tells us, is of a different quality to mathematics. And finish in art is adding more fact.
    cuda language English<asr_text>Painting, he tells us, is of a different quality to mathematics, and finish in art is adding more fact.
    ref  PAINTING HE TELLS US IS OF A DIFFERENT QUALITY TO MATHEMATICS AND FINISH IN ART IS ADDING MORE FACT
  differs 1272-128104-0013
    cpu  language English<asr_text>Mr. Quilter has missed his chance, for he has failed even to make himself the tupper of painting.
    cuda language English<asr_text>Mr. Quilter has missed his chance; for he has failed even to make himself the tupper of painting.
    ref  MISTER QUILTER HAS MISSED HIS CHANCE FOR HE HAS FAILED EVEN TO MAKE HIMSELF THE TUPPER OF PAINTING
  differs 1272-128104-0014
    cpu  language English<asr_text>By Harry Quilter, M.A.
    cuda language English<asr_text>By Harry Quilter, M A.
    ref  BY HARRY QUILTER M A
  differs 1272-135031-0013
    cpu  language English<asr_text>Inquired Shaggy, in the metal forest.
    cuda language English<asr_text>Inquired Shaggy. In the metal forest.
    ref  INQUIRED SHAGGY IN THE METAL FOREST
  differs 1272-135031-0019
    cpu  language English<asr_text>That's funny remarked Betsy thoughtfully.
    cuda language English<asr_text>That's funny. remarked Betsy thoughtfully.
    ref  THAT'S FUNNY REMARKED BETSY THOUGHTFULLY
  differs 1272-135031-0022
    cpu  language English<asr_text>True. Agreed. Calico.
    cuda language English<asr_text>True, agreed Calico.
    ref  TRUE AGREED KALIKO
  differs 1272-135031-0023
    cpu  language English<asr_text>Galico went to the big gong and pounded on it, just as Vergato used to do. But no one answered the summons.
    cuda language English<asr_text>Calico went to the big gong and pounded on it just as Rogado used to do, but no one answered the summons.
    ref  KALIKO WENT TO THE BIG GONG AND POUNDED ON IT JUST AS RUGGEDO USED TO DO BUT NO ONE ANSWERED THE SUMMONS
  differs 1272-135031-0024
    cpu  language English<asr_text>Having returned to the royal cavern, Calico first pounded the gong and then sat on the throne wearing Rigodoe's discarded ruby crown and holding in his hand the scepter which Rigodoe had so often thrown at his head.
    cuda language English<asr_text>Having returned to the royal cavern, Calico first pounded the gong and then sat on the throne wearing Ruggedo's discarded ruby crown and holding in his hand the scepter which Ruggedo had so often thrown at his head.
    ref  HAVING RETURNED TO THE ROYAL CAVERN KALIKO FIRST POUNDED THE GONG AND THEN SAT IN THE THRONE WEARING RUGGEDO'S DISCARDED RUBY CROWN AND HOLDING IN HIS HAND THE SCEPTRE WHICH RUGGEDO HAD SO OFTEN THROWN AT HIS HEAD
  differs 1272-141231-0001
    cpu  language English<asr_text>Sweat-covered Brian's body, trickling into the tight-lining cloth that was the only garment he wore.
    cuda language English<asr_text>Sweat-covered Breon's body, trickling into the tight-lining cloth that was the only garment he wore.
    ref  SWEAT COVERED BRION'S BODY TRICKLING INTO THE TIGHT LOINCLOTH THAT WAS THE ONLY GARMENT HE WORE
  differs 1272-141231-0003
    cpu  language English<asr_text>His instant panic was followed by a small sharp blow high on his chest.
    cuda language English<asr_text>His instant panic was followed by a small, sharp blow high on his chest.
    ref  HIS INSTANT OF PANIC WAS FOLLOWED BY A SMALL SHARP BLOW HIGH ON HIS CHEST
  differs 1272-141231-0010
    cpu  language English<asr_text>Particularly so on this last night, when only two of the little cubicles were occupied, the thousands of others standing with dark, empty doors.
    cuda language English<asr_text>Particularly so on this last night, when only two of the little cubicles were occupied, the thousands of others standing with dark empty doors.
    ref  PARTICULARLY SO ON THIS LAST NIGHT WHEN ONLY TWO OF THE LITTLE CUBICLES WERE OCCUPIED THE THOUSANDS OF OTHERS STANDING WITH DARK EMPTY DOORS
  differs 1272-141231-0012
    cpu  language English<asr_text>I'm here because the matter is of utmost importance, and Brand is the one I must see. Now stand aside.
    cuda language English<asr_text>I am here because the matter is of utmost importance, and Brand is the one I must see. Now stand aside.
    ref  I'M HERE BECAUSE THE MATTER IS OF UTMOST IMPORTANCE AND BRANDD IS THE ONE I MUST SEE NOW STAND ASIDE
  differs 1272-141231-0016
    cpu  language English<asr_text>10 seconds.
    cuda language English<asr_text>Ten seconds.
    ref  TEN SECONDS
  differs 1272-141231-0022
    cpu  language English<asr_text>There appeared to be an immediate association with the death trauma, as if the two were inextricably linked into one.
    cuda language English<asr_text>There appeared to be an immediate association with the death drama, as if the two were inextricably linked into one.
    ref  THERE APPEARED TO BE AN IMMEDIATE ASSOCIATION WITH THE DEATH TRAUMA AS IF THE TWO WERE INEXTRICABLY LINKED INTO ONE
  differs 1272-141231-0028
    cpu  language English<asr_text>Irold looked amazed at the sudden fury of the attack, then smiled.
    cuda language English<asr_text>Irol looked amazed at the sudden fury of the attack, then smiled.
    ref  IROLG LOOKED AMAZED AT THE SUDDEN FURY OF THE ATTACK THEN SMILED
  differs 1272-141231-0031
    cpu  language English<asr_text>A wave of despair rolled out from Iroquo. Brian sensed it and knew the fifth point was his.
    cuda language English<asr_text>A wave of despair rolled out from Iroquois. Brian sensed it and knew the fifth point was his.
    ref  A WAVE OF DESPAIR ROLLED OUT FROM IROLG BRION SENSED IT AND KNEW THE FIFTH POINT WAS HIS
voxtral-mini-3b: this build's CPU server repeats 2 of 2 recorded texts
  20/73 clips, 41 s
  40/73 clips, 81 s
  60/73 clips, 120 s
voxtral-mini-3b: WER cuda 3.57% (41), cpu 3.74% (43) of 1150 words, -0.17 points -> PASS; every request on the resident: True
  exploratory: 481.0 s of audio in 145.8 s, RTF 3.30; the record's cuda passes took [1456.613, 1449.704] s
  differs 1272-128104-0003
    cpu  He has grave doubts whether Sir Frederick Layton's work is really Greek after all, and can discover in it but little of Rocky Ithaca.
    cuda He has grave doubts whether Sir Frederick Layton's work is really Greek after all, and can discover in it but little of rocky Ithaca.
    ref  HE HAS GRAVE DOUBTS WHETHER SIR FREDERICK LEIGHTON'S WORK IS REALLY GREEK AFTER ALL AND CAN DISCOVER IN IT BUT LITTLE OF ROCKY ITHACA
  differs 1272-128104-0004
    cpu  Linnell's pictures are a sort of up guards and Adam paintings, and Mason's exquisite idylls are as national as a jingo poem. Mr. Burkett Foster's landscapes smile at one much in the same way that Mr. Carker used to flash his teeth. And Mr. John Collier gives his sitter a cheerful slap on the back before he says, like a shampooer in a Turkish bath, Next, man!
    cuda Linnell's pictures are a sort of up guards and Adam paintings, and Mason's exquisite idylls are as national as a jingo poem. Mr. Burkett Foster's landscapes smile at one much in the same way that Mr. Carker used to flash his teeth. And Mr. John Collier gives his sitter a cheerful slap on the back before he says, like a shampooer in a Turkish bath, "Next, man!"
    ref  LINNELL'S PICTURES ARE A SORT OF UP GUARDS AND AT EM PAINTINGS AND MASON'S EXQUISITE IDYLLS ARE AS NATIONAL AS A JINGO POEM MISTER BIRKET FOSTER'S LANDSCAPES SMILE AT ONE MUCH IN THE SAME WAY THAT MISTER CARKER USED TO FLASH HIS TEETH AND MISTER JOHN COLLIER GIVES HIS SITTER A CHEERFUL SLAP ON THE BACK BEFORE HE SAYS LIKE A SHAMPOOER IN A TURKISH BATH NEXT MAN
  differs 1272-128104-0006
    cpu  On the general principles of art, Mr. Kilter writes with equal lucidity.
    cuda On the general principles of art, Mr. Krilter writes with equal lucidity.
    ref  ON THE GENERAL PRINCIPLES OF ART MISTER QUILTER WRITES WITH EQUAL LUCIDITY
  differs 1272-128104-0014
    cpu  By Harry Kilter, M.A.
    cuda by Harry Kilter, M.A.
    ref  BY HARRY QUILTER M A
  differs 1272-135031-0004
    cpu  The king is flooded with disgrace and your friends are asking for you.
    cuda The king is fled in disgrace, and your friends are asking for you."
    ref  THE KING HAS FLED IN DISGRACE AND YOUR FRIENDS ARE ASKING FOR YOU
  differs 1272-135031-0005
    cpu  I begged Ruggedo long ago to send him away, but he would not do so.
    cuda I begged Rugado long ago to send him away, but he would not do so.
    ref  I BEGGED RUGGEDO LONG AGO TO SEND HIM AWAY BUT HE WOULD NOT DO SO
  differs 1272-135031-0010
    cpu  In fact, there's nothing he can do in these dominions as well as our gnomes, whose numbers are so great that it worries us to keep them all busy.
    cuda In fact, there's nothing he can do in these dominions, as well as our gnomes, whose numbers are so great that it worries us to keep them all busy.
    ref  IN FACT THERE IS NOTHING HE CAN DO IN THESE DOMINIONS AS WELL AS OUR NOMES WHOSE NUMBERS ARE SO GREAT THAT IT WORRIES US TO KEEP THEM ALL BUSY
  differs 1272-135031-0018
    cpu  Oh no, I'm quite sure he didn't.
    cuda Oh, no, I'm quite sure he didn't.
    ref  OH NO I'M QUITE SURE HE DIDN'T
  differs 1272-135031-0019
    cpu  "That's funny," remarked Betsy thoughtfully.
    cuda "That's funny," remarked Betsy, thoughtfully.
    ref  THAT'S FUNNY REMARKED BETSY THOUGHTFULLY
  differs 1272-135031-0023
    cpu  Calico went to the big gong and pounded on it just as Vergo used to do, but no one answered the summons.
    cuda Calico went to the big gong and pounded on it just as Vergado used to do, but no one answered the summons.
    ref  KALIKO WENT TO THE BIG GONG AND POUNDED ON IT JUST AS RUGGEDO USED TO DO BUT NO ONE ANSWERED THE SUMMONS
  differs 1272-141231-0003
    cpu  His instant panic was followed by a small sharp blow high on his chest.
    cuda His instant panic was followed by a small, sharp blow high on his chest.
    ref  HIS INSTANT OF PANIC WAS FOLLOWED BY A SMALL SHARP BLOW HIGH ON HIS CHEST
  differs 1272-141231-0009
    cpu  The contestants in the 20s needed undisturbed rest, therefore nights in the dormitories were as quiet as death.
    cuda The contestants in the 20s needed undisturbed rest. Therefore, nights in the dormitories were as quiet as death.
    ref  THE CONTESTANTS IN THE TWENTIES NEEDED UNDISTURBED REST THEREFORE NIGHTS IN THE DORMITORIES WERE AS QUIET AS DEATH
  differs 1272-141231-0010
    cpu  particularly so on this last night when only two of the little cubicles were occupied, the thousands of others standing with dark, empty doors.
    cuda Particularly so on this last night, when only two of the little cubicles were occupied, the thousands of others standing with dark, empty doors.
    ref  PARTICULARLY SO ON THIS LAST NIGHT WHEN ONLY TWO OF THE LITTLE CUBICLES WERE OCCUPIED THE THOUSANDS OF OTHERS STANDING WITH DARK EMPTY DOORS
  differs 1272-141231-0015
    cpu  There was silence then, and, still wondering, Brionne was once more asleep.
    cuda There was silence then, and, still wondering, Brianne was once more asleep.
    ref  THERE WAS SILENCE THEN AND STILL WONDERING BRION WAS ONCE MORE ASLEEP
  differs 1272-141231-0016
    cpu  10 seconds.
    cuda Ten seconds.
    ref  TEN SECONDS
  differs 1272-141231-0031
    cpu  A wave of despair rolled out from Irolg. Brean sensed it and knew the fifth point was his.
    cuda A wave of despair rolled out from Irolg. Breen sensed it and knew the fifth point was his.
    ref  A WAVE OF DESPAIR ROLLED OUT FROM IROLG BRION SENSED IT AND KNEW THE FIFTH POINT WAS HIS
wer: PASS
```
