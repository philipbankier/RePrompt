from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, Response
from fastapi.responses import HTMLResponse, JSONResponse

from .vlm_client import LMStudioClient
from .prompting import build_system_prompt, build_user_prompt_for_reprompt_v1
from .json_utils import gentle_repair
from .prompt_schema import RepromptV1
from .adapters import to_banana_pro, banana_text_fallback
from .image_utils import (
    resize_and_encode_base64_from_bytes,
    smart_bucket,
    sha256_bytes,
)


DEFAULT_LM_URL = "http://127.0.0.1:1234/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3-vl-8b-instruct"

app = FastAPI(title="RePrompt Web", version="0.1.0")


@app.get("/health")
def health():
    return {"ok": True, "ts": datetime.utcnow().isoformat()}


@app.get("/", response_class=HTMLResponse)
def index():
    # Minimal inline HTML+JS for quick local use
    return HTMLResponse(
        content=f"""
<!doctype html>
<html>
<head>
  <meta charset='utf-8'/>
  <meta name='viewport' content='width=device-width, initial-scale=1'/>
  <title>RePrompt Web</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial; margin: 24px; }}
    .row {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
    input[type=text] {{ width: 420px; max-width: 100%; }}
    .card {{ border: 1px solid #ddd; padding: 12px; border-radius: 8px; margin: 12px 0; }}
    .pill {{ padding: 2px 8px; border: 1px solid #ccc; border-radius: 999px; font-size: 12px; }}
    pre {{ background: #f7f7f7; padding: 8px; overflow: auto; border-radius: 6px; }}
    .copy {{ font-size: 12px; margin-left: 6px; }}
  </style>
  <script>
    async function onSubmit(ev) {{
      ev.preventDefault();
      const form = document.getElementById('f');
      const fd = new FormData(form);
      const out = document.getElementById('out');
      out.innerHTML = 'Processing...';
      const res = await fetch('/api/analyze', {{ method: 'POST', body: fd }});
      const data = await res.json();
      out.innerHTML = '';
      (data.results || []).forEach(r => {{
        const card = document.createElement('div');
        card.className = 'card';
        const meta = r.meta || {{}};
        const h = document.createElement('div');
        h.innerHTML = `<strong>${{r.filename || '(uploaded image)'}} </strong>` +
                      ` <span class='pill'>${{meta.width}}x${{meta.height}}</span>` +
                      ` <span class='pill'>${{meta.bucket}} ${{meta.bucket_size}}</span>`;
        const pre1 = document.createElement('pre');
        pre1.textContent = JSON.stringify(r.prompt_json, null, 2);
        const btn1 = document.createElement('button'); btn1.className='copy'; btn1.textContent='Copy JSON';
        btn1.onclick = () => navigator.clipboard.writeText(JSON.stringify(r.prompt_json));

        const pre2 = document.createElement('pre');
        pre2.textContent = r.text_fallback || '';
        const btn2 = document.createElement('button'); btn2.className='copy'; btn2.textContent='Copy Text';
        btn2.onclick = () => navigator.clipboard.writeText(r.text_fallback || '');

        card.appendChild(h);
        card.appendChild(btn1); card.appendChild(pre1);
        card.appendChild(btn2); card.appendChild(pre2);
        out.appendChild(card);
      }});
    }}
  </script>
</head>
<body>
  <h1>RePrompt Web</h1>
  <form id='f' onsubmit='onSubmit(event)'>
    <div class='row'>
      <label>LM URL <input type='text' name='lm_url' value='{DEFAULT_LM_URL}'/></label>
      <label>Model <input type='text' name='vlm_model' value='{DEFAULT_MODEL}'/></label>
    </div>
    <div class='row'>
      <label>Target
        <select name='target'>
          <option value='banana-pro' selected>banana-pro</option>
        </select>
      </label>
      <label>Temperature <input type='number' step='0.05' name='temperature' value='0.1' style='width:80px'/></label>
      <label>Max Side <input type='number' name='max_side' value='1024' style='width:90px'/></label>
    </div>
    <div class='row'>
      <input type='file' name='images' accept='image/*' multiple required/>
      <button type='submit'>Analyze</button>
    </div>
  </form>
  <div id='out'></div>
</body>
</html>
        """,
        status_code=200,
    )


@app.post("/api/analyze")
async def analyze(
    images: List[UploadFile] = File(...),
    target: str = Form("banana-pro"),
    lm_url: str = Form(DEFAULT_LM_URL),
    vlm_model: str = Form(DEFAULT_MODEL),
    temperature: float = Form(0.1),
    max_side: int = Form(1024),
):
    system = build_system_prompt()
    user = build_user_prompt_for_reprompt_v1("Gemini Nano Banana Pro")
    client = LMStudioClient(base_url=lm_url, model=vlm_model, timeout=90, temperature=temperature)

    results = []
    for up in images:
        data = await up.read()
        sha = sha256_bytes(data)
        enc = resize_and_encode_base64_from_bytes(data, max_side=max_side)
        bw, bh, bucket_label = smart_bucket(enc.width, enc.height)

        try:
            raw = client.describe_image(enc.b64, system, user, max_tokens=1200)
        except Exception as e:
            results.append({
                "filename": up.filename,
                "error": str(e),
                "meta": {"sha256": sha, "width": enc.width, "height": enc.height, "bucket": bucket_label, "bucket_size": f"{bw}x{bh}"},
            })
            continue

        parsed = gentle_repair(raw)
        if not isinstance(parsed, dict):
            parsed = {"version": "reprompt.v1", "subject": "image"}
        if "version" not in parsed:
            parsed["version"] = "reprompt.v1"

        tech = parsed.setdefault("technical", {})
        if "aspect_ratio" not in tech:
            ar = "1:1"
            if bucket_label == "landscape": ar = "4:3"
            elif bucket_label == "portrait": ar = "3:4"
            tech["aspect_ratio"] = ar
        tech.setdefault("resolution", "2K")
        outblk = parsed.setdefault("output", {"num_images": 1})
        outblk.setdefault("num_images", 1)

        try:
            rep = RepromptV1.model_validate(parsed)
        except Exception:
            rep = RepromptV1(subject=str(parsed.get("subject", "image")))

        if target.lower() == "banana-pro":
            prompt_json = to_banana_pro(rep)
            text_fb = banana_text_fallback(rep)
        else:
            prompt_json = {"task": "image_generation", "preset": target, "version": "1", "prompt": rep.model_dump()}
            text_fb = banana_text_fallback(rep)

        results.append({
            "filename": up.filename,
            "prompt_json": prompt_json,
            "text_fallback": text_fb,
            "meta": {
                "sha256": sha,
                "width": enc.width,
                "height": enc.height,
                "bucket": bucket_label,
                "bucket_size": f"{bw}x{bh}",
            },
            "vlm": {"model": vlm_model, "url": lm_url},
        })

    return JSONResponse({"results": results})


def run(host: str = "127.0.0.1", port: int = 8765):
    import uvicorn

    uvicorn.run("reprompt.webapp:app", host=host, port=port, reload=False)

