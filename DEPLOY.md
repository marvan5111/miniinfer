# Putting the demo online

The server serves its own chat page at `/`, so one container is the whole website. The portfolio (GitHub Pages) can only
link to it, because a static site cannot run the model.

What the image contains: the `miniinfer` binary and SmolLM2-135M-Instruct (about 270 MB), started with int8 weights.
Memory use is about 0.5 GB for this model, so pick a host with at least 1 GB of RAM.

Built-in limits for a public page (flags of `miniinfer serve`, set in the `Dockerfile`):
- `--max-in-flight 6`: one request is generated at a time; up to five more may wait; the seventh gets a 503 and the page shows
  "busy, try again". Without this, a few visitors would queue each other for minutes.
- `--max-reply-tokens 300`: no request can ask for a longer reply.
- The page and API have no login and no per-visitor rate limit. The server does not store prompts or replies.
  (The host may keep its own logs.) That is fine for a small demo, not for a service.

## Option A: Hugging Face Space (Docker)

Hugging Face's documentation currently says the free CPU tier is 2 vCPU and 16 GB, but also that running a Docker Space on
compute may need a paid plan. Check what your account is offered when you create the Space.

1. On huggingface.co: New Space, SDK **Docker**, template **Blank**, hardware **CPU basic**, visibility **Public**.
2. Clone the empty Space (git asks for your Hugging Face username and a **write** access token as the password; you type
   those yourself):
   ```
   git clone https://huggingface.co/spaces/YOUR_NAME/miniinfer space
   ```
3. From the project folder, copy the project in (not `target`, `models` or the zips), then replace the Space's README with the one that
   has the Space settings:
   ```
   robocopy . ..\space /E /XD target models .git deploy /XF *.zip
   copy deploy\huggingface\README.md ..\space\README.md
   ```
4. Push. The first build compiles Rust and downloads the model, about 10 to 15 minutes:
   ```
   cd ..\space
   git add .
   git commit -m "miniinfer demo"
   git push
   ```
5. The Space page shows the chat when the build is done. The address is `https://YOUR_NAME-miniinfer.hf.space`.

## Option B: any other Docker host (Fly.io, Render, a VPS, Railway)

```
docker build -t miniinfer .
docker run -p 7860:7860 -e MINIINFER_THREADS=4 miniinfer
```

Set `MINIINFER_THREADS` to the number of CPU cores. The container listens on `$PORT` (default 7860). Hosts that give
512 MB of RAM are too small.

## Option C: run it on your own computer and share a temporary link

A modern desktop CPU is much faster than a free cloud CPU. With Docker running the server (see the README) on port 8080,
Cloudflare's quick tunnel gives a public https link without an account:

```
cloudflared tunnel --url http://localhost:8080
```

It prints a `https://....trycloudflare.com` address. The link only works while your computer and that command are running,
and it changes each time. Good for showing someone live, not for a link on a resume.
