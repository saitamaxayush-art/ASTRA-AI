/**
 * In-browser computations on REAL recorded frames, used only in sample mode
 * (no backend). Everything here is an exact, documented operation:
 *  - decode a display PNG back to Kelvin (display mapping 170-340 K, inverted),
 *  - the linear method: (1 - t) * T0 + t * T1 in Kelvin,
 *  - |prediction - ground truth| (residual), and the linear method's
 *    confidence heuristic exp(-|T0 - T1| / 10 K).
 * Inputs are 8-bit display PNGs, so Kelvin values carry a quantisation step
 * of 170 / 255 = 0.67 K. The UI labels these outputs "computed in browser".
 */

const K_MIN = 170;
const K_SPAN = 170;

export interface KelvinImage {
  w: number;
  h: number;
  k: Float32Array;
}

const cache = new Map<string, Promise<KelvinImage>>();

export function decodeKelvin(dataUri: string): Promise<KelvinImage> {
  const hit = cache.get(dataUri);
  if (hit) return hit;
  const p = new Promise<KelvinImage>((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const g = c.getContext("2d", { willReadFrequently: true })!;
      g.drawImage(img, 0, 0);
      const d = g.getImageData(0, 0, c.width, c.height).data;
      const k = new Float32Array(c.width * c.height);
      for (let i = 0; i < k.length; i++) k[i] = K_MIN + K_SPAN - (d[i * 4] / 255) * K_SPAN; // inverted: bright = cold
      resolve({ w: c.width, h: c.height, k });
    };
    img.onerror = () => reject(new Error("Could not decode recorded frame"));
    img.src = dataUri;
  });
  cache.set(dataUri, p);
  return p;
}

function toPng(w: number, h: number, fill: (i: number, px: Uint8ClampedArray, o: number) => void): string {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d")!;
  const img = g.createImageData(w, h);
  for (let i = 0; i < w * h; i++) fill(i, img.data, i * 4);
  g.putImageData(img, 0, 0);
  return c.toDataURL("image/png");
}

export function kelvinToDisplay(im: KelvinImage): string {
  return toPng(im.w, im.h, (i, px, o) => {
    const v = Math.round(((K_MIN + K_SPAN - im.k[i]) / K_SPAN) * 255);
    px[o] = px[o + 1] = px[o + 2] = Math.max(0, Math.min(255, v));
    px[o + 3] = 255;
  });
}

export function linearBlend(a: KelvinImage, b: KelvinImage, t: number): KelvinImage {
  const k = new Float32Array(a.k.length);
  for (let i = 0; i < k.length; i++) k[i] = (1 - t) * a.k[i] + t * b.k[i];
  return { w: a.w, h: a.h, k };
}

// Turbo colormap, polynomial approximation (Mikhailov, Google 2019).
function turbo(x: number): [number, number, number] {
  x = Math.min(1, Math.max(0, x));
  const r = 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [r * 255, g * 255, b * 255];
}

const VIRIDIS = [
  [68, 1, 84],
  [65, 68, 135],
  [42, 120, 142],
  [34, 168, 132],
  [122, 209, 81],
  [253, 231, 37],
];
function viridis(x: number): [number, number, number] {
  x = Math.min(1, Math.max(0, x)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x));
  const f = x - i;
  const a = VIRIDIS[i];
  const b = VIRIDIS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function residual(pred: KelvinImage, gt: KelvinImage) {
  const e = new Float32Array(pred.k.length);
  let max = 0;
  let sum = 0;
  for (let i = 0; i < e.length; i++) {
    e[i] = Math.abs(pred.k[i] - gt.k[i]);
    sum += e[i];
    if (e[i] > max) max = e[i];
  }
  const image = toPng(pred.w, pred.h, (i, px, o) => {
    const [r, g, b] = turbo(max ? e[i] / max : 0);
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = 255;
  });
  return { image, max_error_k: max, mean_error_k: sum / e.length, errors: e };
}

export function linearConfidence(a: KelvinImage, b: KelvinImage) {
  const c = new Float32Array(a.k.length);
  let sum = 0;
  let min = 1;
  let max = 0;
  for (let i = 0; i < c.length; i++) {
    c[i] = Math.exp(-Math.abs(a.k[i] - b.k[i]) / 10);
    sum += c[i];
    if (c[i] < min) min = c[i];
    if (c[i] > max) max = c[i];
  }
  const image = toPng(a.w, a.h, (i, px, o) => {
    const [r, g, bb] = viridis(c[i]);
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = bb;
    px[o + 3] = 255;
  });
  return { image, mean: sum / c.length, min, max };
}

export function rmse(a: KelvinImage, b: KelvinImage) {
  let s = 0;
  for (let i = 0; i < a.k.length; i++) s += (a.k[i] - b.k[i]) ** 2;
  return Math.sqrt(s / a.k.length);
}
