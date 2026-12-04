# Video KYC Liveness Check

**This is a prototype, not certified for real banking use.**

Static site: `index.html`, `style.css`, `app.js`.

## Run locally
    python3 -m http.server 8000
Open http://localhost:8000. Opening index.html by double-click will not work.

## Host free (HTTPS is required for the camera)
- **GitHub Pages:** create a repository, upload the files to its root, then Settings → Pages → Deploy from a branch → main / root.
- **Netlify:** drag the folder onto https://app.netlify.com/drop
- **Cloudflare Pages:** create a Pages project and upload the folder.

## Privacy
Images and video are processed in the browser and never uploaded or saved. Libraries and models are
downloaded from cdn.jsdelivr.net and storage.googleapis.com, and your host and those servers see
normal web requests (such as IP address). The audit report is saved only when you click download.

## Decision rules (edit `CFG` in app.js)
| Result | When |
|---|---|
| FAIL | Face distance above 0.60, action timeout, more than one face, or the face changes mid-check |
| MANUAL REVIEW | Distance 0.50 to 0.60, a bad frame, small or unclear ID face, dim light, face left the frame, brief second face |
| PASS | None of the above |

## Limitations
- Random actions stop a printed photo, but not deepfakes, virtual cameras or a well-prepared replay.
- All checks run on the user's device, so a technical user can alter the code or the report. Real use needs server-side verification.
- It does not check that the ID itself is genuine.
- Thresholds are untested starting values. Accuracy can differ across lighting, cameras and demographic groups.

## Test with a real camera
Your own ID (PASS), someone else's ID (FAIL), a second person in frame (FAIL), doing nothing (FAIL), dim light (MANUAL REVIEW).
