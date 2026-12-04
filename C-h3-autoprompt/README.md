# Pack C: H3 AutoPrompt

Builds [MiniMax H3](https://www.minimax.io)'s strict structured video prompt from your reference pictures, video and audio plus a short plain-language brief. Category: `conditioning/video_models/h3_autoprompt`.

| Node | Does |
|---|---|
| **H3 AutoPrompt: Structured Media Loader** | Load references and tag each one (subject, frame anchor, motion reference, dialogue, voice timbre, ambience...) in an in-graph panel. |
| **H3 AutoPrompt: Prompt Writer** | Write the prompt yourself. Typing `subj`, `pic`/`img`, `vid`, `aud` or `<` in a shot box autocompletes the connected loader's tags (`<Subject 1>`, `<Picture 2>`...), with thumbnails for images. Outputs a plain-sentence legend of what each reference is for plus your shots and dialogue. Comic and Replace modes build their text from the loader. Can run the Ref2VA prompt rewriter itself (text in `[brackets]` is kept word for word), or feed H3 directly; `media` goes to the Reference Splitter. |
| **H3 AutoPrompt: Reference Splitter** | Splits the bundled references into `picture_N` / `video_N` / `audio_N` outputs for native H3 nodes. |
| **H3 AutoPrompt: Motion Guide (Time-to-Move)** | Goes on the model line; when the loader's Motion tab has a dragged path, the sampler follows it. Does nothing otherwise. |

**Requirements:** see `requirements.txt` (core: `torch`, `Pillow`, `numpy`; plus `av` or `ffmpeg`). Optional: `opencv-python` (Video Style and Comic tabs), `pytesseract` + `onnxruntime` (comic mode). Standalone: needs no other node pack, and its outputs feed ComfyUI's built-in MiniMax H3 nodes.

Install: copy `ComfyUI-H3-AutoPrompt` into `ComfyUI/custom_nodes`, `pip install -r requirements.txt`.
