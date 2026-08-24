# Dewatering Risk Console — Railway deployment

This directory is a self-contained deployable package for the interactive dashboard.
It has no dependency on the rest of the MCMC_pump_test_analysis repo at runtime.

```
deploy/
├── Dockerfile        Serves public/index.html on $PORT via Python's stdlib http.server
├── railway.toml       Tells Railway to build with the Dockerfile
├── public/
│   └── index.html    The built dashboard (fonts + data embedded, ~1.3 MB) -- this is
│                      the ONLY file that ends up in the deployed image
└── source/            Not deployed (see .dockerignore) -- kept here so the dashboard
    ├── dashboard_template.html   can be rebuilt without needing the full repo:
    ├── dashboard_data.json         cd source && python build_dashboard.py
    ├── build_dashboard.py          then: cp dashboard.html ../public/index.html
    └── fonts/
```

## Deploy

### Option A — Railway CLI

```bash
npm install -g @railway/cli   # if you don't have it
cd example/dewatering_example/deploy
railway login
railway init                  # creates a new Railway project, or `railway link` an existing one
railway up
```

Railway will detect `railway.toml`, build the `Dockerfile`, and give you a public URL.

### Option B — GitHub-linked deploy

1. Push this repo to GitHub (if not already).
2. In the Railway dashboard: **New Project → Deploy from GitHub repo** → select this repo.
3. In the new service's **Settings → Source**, set **Root Directory** to `example/dewatering_example/deploy`.
4. Railway will pick up `railway.toml`/`Dockerfile` automatically and deploy on every push.

Either way, no environment variables or database are needed -- the dashboard is fully
static, with all data and fonts embedded at build time.

## Test locally before deploying

```bash
cd example/dewatering_example/deploy
docker build -t dewatering-dashboard .
docker run -p 8080:8080 dewatering-dashboard
# open http://localhost:8080
```

## Updating the deployed dashboard

The dashboard is static -- to ship a change you rebuild `public/index.html` and redeploy:

```bash
# 1. Edit source/dashboard_template.html, or regenerate source/dashboard_data.json
#    from the main repo (see ../README.md) and copy it into source/.

# 2. Rebuild:
cd example/dewatering_example/deploy/source
python build_dashboard.py
cp dashboard.html ../public/index.html

# 3. Redeploy:
cd ..
railway up          # CLI flow
# -- or just `git push` if using the GitHub-linked flow
```