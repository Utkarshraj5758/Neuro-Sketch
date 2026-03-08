/* ============================================================
   app.js — Core Logic (Drawing + Tesseract OCR)
   ============================================================ */

const AirApp = (() => {
  const ocrCanvas = document.getElementById('ocrCanvas');
  const ocrCtx = ocrCanvas.getContext('2d');
  
  const outputCanvas = document.getElementById('outputCanvas');
  const outCtx = outputCanvas.getContext('2d');

  const textOutput = document.getElementById('textOutput');
  const ocrStatus = document.getElementById('ocrStatus');
  const indicator = document.getElementById('writingIndicator');
  const btnClear = document.getElementById('btnClear');

  let ocrWorker = null;
  let isOcrReady = false;
  
  let currentStroke = [];
  let isPenDown = false;
  let hasDrawn = false;
  
  // Debounce logic for triggering OCR
  let ocrTimer = null;
  const OCR_DELAY = 1500; // Wait 1.5s after writing stops before running OCR

  // ---- Initialize Tesseract.js v5 ----
  async function initOCR() {
    clearBoards();
    try {
      ocrWorker = await Tesseract.createWorker('eng', 1, {
        logger: m => {
          if (m.status === 'recognizing text') {
            ocrStatus.textContent = `OCR: ${Math.round(m.progress * 100)}%`;
          }
        }
      });
      
      // Configure Tesseract to look for single words or lines, filtering only letters/numbers
      await ocrWorker.setParameters({
        tessedit_char_whitelist: 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ',
        tessedit_pageseg_mode: '7', // Treat the image as a single text line.
      });

      isOcrReady = true;
      ocrStatus.textContent = 'OCR: Ready ✓';
      ocrStatus.className = 'badge ready';
    } catch (err) {
      console.error('OCR Init Error:', err);
      ocrStatus.textContent = 'OCR: Failed';
      ocrStatus.className = 'badge error';
    }
  }

  // ---- Canvas Setup ----
  function clearBoards() {
    // OCR canvas (high contrast: white bg, black text)
    ocrCtx.fillStyle = '#ffffff';
    ocrCtx.fillRect(0, 0, ocrCanvas.width, ocrCanvas.height);
    
    // Output canvas (transparent bg, white/cyan trailing text)
    outCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);

    textOutput.innerHTML = '<span class="placeholder-text">Waiting for your air writing...</span>';
    hasDrawn = false;
    currentStroke = [];
  }

  // ---- Handle Gesture Callbacks from hands.js ----
  function handleGesture(isWriting, x, y) {
    if (!isWriting) {
      if (isPenDown) {
        // Just lifted the pen
        isPenDown = false;
        currentStroke = [];
        
        // Start OCR cooldown timer
        clearTimeout(ocrTimer);
        ocrTimer = setTimeout(runOCR, OCR_DELAY);
        indicator.classList.add('hidden');
      }
      return;
    }

    // Is writing
    if (!isPenDown && isOcrReady) {
      isPenDown = true;
      clearTimeout(ocrTimer); // Cancel pending OCR since they started writing again
      indicator.classList.remove('hidden');
      if (!hasDrawn) {
        textOutput.innerHTML = ''; // Clear placeholder
        hasDrawn = true;
      }
    }

    if (x === null || y === null) return;

    currentStroke.push({ x, y });
    drawStroke();
  }

  // ---- Drawing Logic ----
  function drawStroke() {
    if (currentStroke.length < 2) return;

    const p1 = currentStroke[currentStroke.length - 2];
    const p2 = currentStroke[currentStroke.length - 1];

    // Draw on OCR canvas (thick black ink)
    ocrCtx.beginPath();
    ocrCtx.moveTo(p1.x, p1.y);
    ocrCtx.lineTo(p2.x, p2.y);
    ocrCtx.strokeStyle = '#000000';
    ocrCtx.lineWidth = 14; // Important that lines aren't too thin
    ocrCtx.lineCap = 'round';
    ocrCtx.lineJoin = 'round';
    ocrCtx.stroke();

    // Draw on visual canvas (glow effect)
    outCtx.beginPath();
    outCtx.moveTo(p1.x, p1.y);
    outCtx.lineTo(p2.x, p2.y);
    outCtx.strokeStyle = '#06b6d4';
    outCtx.lineWidth = 8;
    outCtx.lineCap = 'round';
    outCtx.lineJoin = 'round';
    outCtx.shadowColor = '#06b6d4';
    outCtx.shadowBlur = 15;
    outCtx.stroke();
    outCtx.shadowBlur = 0; // reset
  }

  // ---- Image Processing Utility ----
  function getBoundingBox(ctx, width, height) {
    const imgData = ctx.getImageData(0, 0, width, height);
    const pixels = imgData.data;
    let minX = width, minY = height, maxX = 0, maxY = 0;
    let found = false;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const r = pixels[idx];
        
        // If not white, it's ink (we look for <200 instead of 255 to allow some anti-aliasing)
        if (r < 200) { 
          found = true;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (!found) return null;
    return { minX, minY, maxX, maxY };
  }

  // ---- OCR Execution ----
  async function runOCR() {
    if (!isOcrReady || !hasDrawn) return;

    ocrStatus.textContent = 'OCR: Processing...';
    ocrStatus.className = 'badge loading';

    const bounds = getBoundingBox(ocrCtx, ocrCanvas.width, ocrCanvas.height);
    
    if (!bounds) {
      ocrStatus.textContent = 'OCR: Ready ✓';
      ocrStatus.className = 'badge ready';
      return;
    }

    // Add healthy padding (Tesseract needs white space around characters)
    const pad = 50;
    const x = Math.max(0, bounds.minX - pad);
    const y = Math.max(0, bounds.minY - pad);
    const w = Math.min(ocrCanvas.width - x, (bounds.maxX - bounds.minX) + (pad * 2));
    const h = Math.min(ocrCanvas.height - y, (bounds.maxY - bounds.minY) + (pad * 2));

    const imageData = ocrCtx.getImageData(x, y, w, h);
    
    // Create a temporary canvas for the cropped image
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = w;
    tempCanvas.height = h;
    const tCtx = tempCanvas.getContext('2d');
    
    // Fill white background explicitly just in case
    tCtx.fillStyle = '#ffffff';
    tCtx.fillRect(0, 0, w, h);
    tCtx.putImageData(imageData, 0, 0);

    try {
      const { data: { text, confidence } } = await ocrWorker.recognize(tempCanvas);
      
      const cleaned = text.trim();
      if (cleaned.length > 0) {
        const span = document.createElement('span');
        span.innerHTML = `<strong>${cleaned}</strong> <span style="font-size:0.5em;color:#34d399">(${confidence.toFixed(1)}%)</span> `;
        span.style.animation = 'fadeIn 0.5s ease-out';
        textOutput.appendChild(span);
        textOutput.scrollTop = textOutput.scrollHeight;
      } else {
         const span = document.createElement('span');
         span.innerHTML = `<span style="font-size:0.8em;color:#f87171">(could not read)</span> `;
         textOutput.appendChild(span);
      }

      // Keep the text output, clear the boards
      setTimeout(() => {
        ocrCtx.fillStyle = '#ffffff';
        ocrCtx.fillRect(0, 0, ocrCanvas.width, ocrCanvas.height);
        outCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
        hasDrawn = false;
        currentStroke = [];
      }, 500);

    } catch (err) {
      console.error('OCR Process Error:', err);
    } finally {
      ocrStatus.textContent = 'OCR: Ready ✓';
      ocrStatus.className = 'badge ready';
    }
  }

  // ---- Init ----
  function init() {
    btnClear.addEventListener('click', clearBoards);
    initOCR();
    AirHands.init(handleGesture);
  }

  return { init };
})();

// Start the app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
  AirApp.init();
});
