# ORBITAL Flight Deck — interactive 3D HUD

A browser-based spacecraft cockpit and HUD prototype built with Three.js.

## Preview locally
Open this directory through a local static web server because browser ES modules require HTTP:
- Run: python -m http.server 8000
- Visit: http://localhost:8000

## Prototype features
- Real-time Three.js 3D cockpit console with metallic bezels, glass instrument faces, needles, toggle switches and emissive lighting.
- Holographic central ship display, starfield and animated navigation rings.
- Flight telemetry, attitude, engine temperature/output and proximity radar.
- Interactive system toggles, throttle slider, target cycling, radar ping, landing gear, camera presets, external view rotation and pause/reset.
- Responsive layout for desktop and mobile.

All telemetry is simulated. No real aircraft or spacecraft control is connected. Three.js is loaded from jsDelivr CDN.

## Cloudflare preview
The GitHub Actions workflow can deploy this static directory to a Cloudflare Pages project when repository secrets CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID and repository variable CLOUDFLARE_PAGES_PROJECT are configured. It is restricted to this feature branch and deploys as a preview branch; it does not touch production or main.
