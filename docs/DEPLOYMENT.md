# Deployment

## Current public demo

**Mode:** Live browser inference.

Existing deployment responded HTTP 200 during this audit.

[Open existing demo](https://mars-rover-terrain-segmentation.pages.dev/)

## Cloudflare Pages settings

| Setting | Value |
| --- | --- |
| Repository | `victorhuii/Mars-Rover-Terrain-Segmentation` |
| Production branch | `main` |
| Framework | None / custom |
| Root directory | Repository root |
| Build command | `npm ci --prefix frontend && npm run build --prefix frontend` |
| Output directory | `frontend/dist` |

Connect this repository in Workers & Pages, select Pages and import the Git repository. The committed `wrangler.jsonc` records the output directory; no credentials or account IDs are committed. Cloudflare supplies the deployed URL after a successful build. Do not add a guessed `pages.dev` URL to the profile.

The existing build copies ONNX Runtime assets and checks `frontend/dist`. The frozen ONNX model and its manifest must be present at the paths expected by the app. Keep `frontend/public/_headers` and dataset/image credits. The model runs locally through browser WASM; no inference server is required. Do not upload private files or training data as build artifacts.

## Full application hosting

**Backend:** None: ONNX Runtime Web executes the frozen model in the browser.

**Storage/jobs:** Static model/WASM assets only; uploads stay in the tab.

**Remaining public-service work:** Already deployed. Preserve checked model identity, NASA/AI4Mars credits and asset-size checks; actual device performance and full browser QA are separate from an HTTP health check.

Static Pages does not execute the existing Python HTTP server or native C++ binaries. Reusing the local server with a public bind address is not sufficient production hardening. Use a supervised/containerized service for those runtimes, keep any secrets server-side, and enforce application-specific input/work limits. A Workers port would be a separate implementation and validation effort, not an automatic setting.

## Release checks

- Build/check the exact output directory; deploy only that directory.
- Preserve ownership, source credits and historical/synthetic labels.
- Verify returned HTTPS URL, expected assets, security headers and actual user paths after publishing.
- For API-backed demos, test health, a real data request, exact-origin CORS and visible network errors.
- Keep model artifacts, databases, raw datasets, credentials and private uploads outside the public static bundle.
- Browser visual/audio/device QA was unavailable in this session. Automated checks do not establish that testing.

References: [Cloudflare static HTML](https://developers.cloudflare.com/pages/framework-guides/deploy-anything/), [build settings](https://developers.cloudflare.com/pages/configuration/build-configuration/), [headers](https://developers.cloudflare.com/pages/configuration/headers/), [asset limits](https://developers.cloudflare.com/pages/platform/limits/).
