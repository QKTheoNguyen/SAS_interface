# Docker deployment

## Start and operate

Create `.env` from `.env.example`, set a unique `SAS_USER` and strong `SAS_PASSWORD`, and run `chmod 600 .env`. Compose refuses to start if either is missing, and the image sets `SAS_REQUIRE_AUTH=1` so the gateway also refuses to start without them. The gateway challenges every HTTP route with Basic auth. After successful authentication, it sets an eight-hour signed, HttpOnly session cookie so browser WebSocket handshakes are authenticated too; the cookie is `Secure` when nginx forwards HTTPS.

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f sas-interface
docker compose stop
docker compose start
docker compose down
```

To update, fast-forward the `hackathon` branch, synchronize submodules, then run `docker compose up -d --build`. Rebuilding does not include model checkpoints or caches; these remain in mounted host directories.

## Workers and limits

The Docker config enables `quickconvert` (ASR-BN, kNN-VC, PSST1), `streamvoiceanon` (StreamVoiceAnon, streaming and non-streaming), and `tvtsyn`. `vpc` (ASR-BN VPC, McAdams, SSL BM1, NAC) is installed in the image but disabled in `config.docker.yaml` to save 7.7 GB of GPU memory. `metrics` (metrics panel) and `pii` (PII obfuscation section and live PII panel) are also enabled. `config.docker.yaml` is mounted read-only, so to enable or drop a worker, edit it and run `docker compose up -d` (no rebuild). The gateway accepts at most two conversions/streams at once; additional requests receive a busy response. Input and stream duration limits remain 60 seconds and 300 seconds.

The gateway listens on `0.0.0.0:8000` only inside the container. Docker publishes it solely as `127.0.0.1:8080`; workers bind to container loopback. The process runs as UID/GID 1007 without privileges. The app filesystem is read-only except for `/tmp` and mounted logs/cache directories.

## Nginx location for IT

Add this location inside the existing HTTPS `server` block for your domain. The trailing slash on `proxy_pass` strips `/sas_interface/` before forwarding; the app builds API and WebSocket URLs relative to the page, so the prefix is preserved in the browser.

```nginx
location = /sas_interface {
    return 301 /sas_interface/;
}

location /sas_interface/ {
    proxy_pass http://127.0.0.1:8080/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_read_timeout 360s;
    proxy_buffering off;
    client_max_body_size 50m;
}
```

Do not change the Docker port mapping or publish port 8080 on a non-loopback interface. The Basic `Authorization` header is passed through to the app.

## Data and logs

Model files and reference audio are mounted read-only from `models/`; VPC checkpoints are mounted read-only from `third_party/Voice-Privacy-Challenge-2026/exp/`. Hugging Face, Torch Hub, uv, Numba and torch.compile caches are stored under `.cache/` or `hub/`. StreamVoiceAnon's `pretrained_checkpoints/` is a symlink baked into the image to the pinned snapshot `.cache/huggingface/hub/models--Plachta--StreamVoiceAnon/snapshots/<SVA_REVISION>`; if you change the revision, update both `Dockerfile` and `models/streamvoiceanon/adapter.py`. Some libraries write to fixed paths, so these are mounted writable too: `wav2vec2_checkpoints/` (PSST1's SpeechBrain SER), `hub/` at `/workspace/hub` (ESPnet's s3prl weights), `.cache/xdg` as `~/.cache` (ESPnet model zoo), plus `.cache/nltk_data` and `.cache/moonshine_voice`. Service logs are written under `logs/`.

The container may use 16 of the host's 24 CPUs. Live PII is CPU-bound: with 8 CPUs, detection fell behind real time and starved the VC worker, so streaming delay grew by about 0.3 s per second of audio. With 16 CPUs it stays under 60 ms round trip.

`pids_limit` is 4096 because Docker counts threads: with all six workers the container runs ~590, and StreamVoiceAnon's compiler aborts (`pthread_create failed`) if the limit is hit, which restarts the whole container. GPU use with all six workers is about 27.6 GB (VPC 7.7, metrics 5.3, PII 4.8, quick-convert 4.8, StreamVoiceAnon 3.1, TVTSyn 1.8). Remove `vpc` from `config.docker.yaml` if the GPU is shared with other jobs.

Uploads and generated conversions are processed in memory. Starlette may spool multipart uploads to the container's `/tmp` tmpfs while a request is active; request cleanup removes those temporary files. Generated audio is returned directly and is not retained by the app. The smoke test intentionally writes its sample outputs to `logs/smoke/`.

Run the smoke test against the local service with the same credentials configured in `.env`:

```bash
set -a; . ./.env; set +a
uv run --project gateway python scripts/smoke_test.py --url http://127.0.0.1:8080
```

## Prefix proxy test

The test nginx config proxies to the Compose service over its private Docker network and publishes only loopback port 8081:

```bash
docker run --rm --name sas-prefix-test \
  --network sas_interface_default \
  -p 127.0.0.1:8081:80 \
  -v "$PWD/scripts/nginx-prefix-test.conf:/etc/nginx/conf.d/default.conf:ro" \
  nginx:alpine
```

Then browse `http://127.0.0.1:8081/sas_interface/` or use authenticated curl. Stop the test proxy with Ctrl+C; it is not part of Compose.