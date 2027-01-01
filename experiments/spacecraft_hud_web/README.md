# ORBITAL Flight Deck — interactive 3D HUD

A browser-based spacecraft cockpit and HUD prototype built with Three.js.

## Preview locally
Open this directory through a local static web server because browser ES modules require HTTP:
- Run: python -m http.server 8000
- Visit: http://localhost:8000

## Prototype features
- Real-time Three.js 3D cockpit console with metallic bezels, glass instrument faces, needles, toggle switches and emissive lighting.
- Faceted interceptor model with swept wings, raised holographic canopy and twin engine pods.
- Holographic central ship display, starfield and animated navigation rings.
- Flight telemetry, attitude, engine temperature/output and proximity radar.
- Interactive system toggles, throttle slider, target cycling, radar ping, landing gear, camera presets, external view rotation and pause/reset.
- Responsive layout for desktop and mobile.

All telemetry is simulated. No real aircraft or spacecraft control is connected. Three.js is loaded from jsDelivr CDN.

## Cloudflare Pages preview

Recommended: connect the repository to Cloudflare Pages using the Cloudflare Git integration. Set:
- Production branch: main
- Build command: leave blank
- Build output directory: experiments/spacecraft_hud_web

Cloudflare Pages will treat this feature branch as a preview branch and keep the production deployment on main.

Alternative: the GitHub Actions workflow can deploy this directory directly when repository secrets CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID and repository variable CLOUDFLARE_PAGES_PROJECT are configured. The workflow is restricted to this feature branch. It does not deploy to production or modify main.

## Validation
The branch workflow checks the HTML structure and JavaScript module syntax on every HUD change.
