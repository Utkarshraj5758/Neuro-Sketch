/* ============================================================
   hands.js — MediaPipe Hand Tracking Setup
   ============================================================ */

const AirHands = (() => {
  const videoElement = document.getElementById('inputVideo');
  const canvasElement = document.getElementById('outputCanvas');
  const canvasCtx = canvasElement.getContext('2d');
  const statusBadge = document.getElementById('cameraStatus');

  let isWriting = false;
  let currentPos = null;
  let onGestureCallback = null;

  // Smoothing filter
  let smoothedX = 0;
  let smoothedY = 0;
  const SMOOTHING_FACTOR = 0.3; // Higher = less jitter, but more latency

  function onResults(results) {
    // Clear canvas
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    
    // MediaPipe draws exactly as the camera sees. 
    // We already CSS-mirrored the canvas so we don't need context transform here.

    let handFound = false;

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      handFound = true;
      const landmarks = results.multiHandLandmarks[0];

      // Draw hand landmarks (optional, but helps user see tracking)
      drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, {color: 'rgba(6, 182, 212, 0.4)', lineWidth: 2});
      drawLandmarks(canvasCtx, landmarks, {color: 'rgba(167, 139, 250, 0.6)', lineWidth: 1, radius: 2});

      // Get Index tip (Landmark 8) and Thumb tip (Landmark 4)
      const indexTip = landmarks[8];
      const thumbTip = landmarks[4];

      // Calculate pixel coordinates
      const w = canvasElement.width;
      const h = canvasElement.height;
      
      const ix = indexTip.x * w;
      const iy = indexTip.y * h;
      const tx = thumbTip.x * w;
      const ty = thumbTip.y * h;

      // Distance between index and thumb (used for "pinch" gesture)
      const dist = Math.sqrt(Math.pow(ix - tx, 2) + Math.pow(iy - ty, 2));
      const PINCH_THRESHOLD = 80; // Pixels

      isWriting = dist < PINCH_THRESHOLD;

      // Use midpoint of pinch, or just index tip for drawing
      let targetX = isWriting ? (ix + tx) / 2 : ix;
      let targetY = isWriting ? (iy + ty) / 2 : iy;

      // Apply low-pass filter to smooth out jitter
      if (!currentPos || !isWriting) {
        smoothedX = targetX;
        smoothedY = targetY;
      } else {
        smoothedX = smoothedX + (targetX - smoothedX) * SMOOTHING_FACTOR;
        smoothedY = smoothedY + (targetY - smoothedY) * SMOOTHING_FACTOR;
      }

      currentPos = { x: smoothedX, y: smoothedY };

      // Highlight the precise drawing point (cyan when writing, purple when hovering)
      canvasCtx.beginPath();
      canvasCtx.arc(smoothedX, smoothedY, isWriting ? 8 : 6, 0, 2 * Math.PI);
      canvasCtx.fillStyle = isWriting ? '#06b6d4' : '#a78bfa';
      canvasCtx.fill();
      if (isWriting) {
        canvasCtx.shadowBlur = 10;
        canvasCtx.shadowColor = '#06b6d4';
        canvasCtx.fill();
        canvasCtx.shadowBlur = 0; // reset
      }

      // Notify App
      if (onGestureCallback) {
        // Need to pass the *mirrored* X coordinate back to the app canvas so the drawing
        // logic matches the CSS-mirrored video feed.
        const mirroredX = w - smoothedX;
        onGestureCallback(isWriting, mirroredX, smoothedY);
      }
    } else {
      if (onGestureCallback) {
        onGestureCallback(false, null, null); // Hand lost
      }
    }
    
    canvasCtx.restore();
  }

  function init(callback) {
    onGestureCallback = callback;

    const hands = new Hands({
      locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
      }
    });

    hands.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.7,
      minTrackingConfidence: 0.7
    });

    hands.onResults(onResults);

    const camera = new Camera(videoElement, {
      onFrame: async () => {
        await hands.send({image: videoElement});
      },
      width: 1280,
      height: 720
    });

    camera.start().then(() => {
      statusBadge.textContent = 'Camera: Active';
      statusBadge.className = 'badge ready';
    }).catch(err => {
      console.error(err);
      statusBadge.textContent = 'Camera: Error';
      statusBadge.className = 'badge error';
    });
  }

  return { init };
})();
