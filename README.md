<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://github.com/user-attachments/assets/0aa67016-6eaf-458a-adb2-6e31a0763ed6" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: https://ai.studio/apps/326ecf46-8ff4-45bb-93b1-4def69cade03

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`

## Camera troubleshooting and local smoke test

Use `http://localhost:3000` on the development computer (or HTTPS for a remote deployment). Camera access requires a secure browser context; a plain HTTP LAN address may not expose `navigator.mediaDevices`.

- Allow camera access in the browser's site permissions and close other applications using the camera if necessary.
- If the vision model fails to load, check network connectivity and reload the page.
- Start the camera and verify that the preview and face tracking respond to movement.
- If camera access is denied, verify that the app reports an error; restore permission and retry.
- Use synthetic or consenting developer inputs only. Do not use patient recordings or real clinical data for smoke tests.

These checks exercise camera setup, not clinical accuracy. Do not deploy with a browser-exposed API credential; rotate any exposed credential and move privileged model calls to a secured backend first.
