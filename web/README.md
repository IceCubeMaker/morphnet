# MorphNet Web

Client-side training, web-based dashboard.

## Run the server locally

```bash
python3 web/server.py --data ./data --port 47720
```

Environment variables: `MORPHNET_DATA`, `MORPHNET_BIND`, `MORPHNET_PORT`, `MORPHNET_TOKEN`, `MORPHNET_ALLOWED_HOSTS`.

## Deploy

```bash
bash web/deploy.sh
```

## Client worker

Training happens on the client, never on the server:

```bash
python3 -m morphnet worker --server http://127.0.0.1:47720 --workdir ~/.cache/morphnet/worker
```

Use `--once` to process a single job and exit.
