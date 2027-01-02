// Giving memory back at once. Safari only looks for what nobody needs any more when the page has grown to about twice its size, and until then every
// camera picture that was read stays: 40 to 120 MB a second, up to 600 MB, and a phone ends a page that takes too much, without a word.

// The pixels of an ImageData, or another array that nobody will read again. It is empty afterwards.
let bin = null;
export function free(view) {
  const b = view?.buffer ?? view; if (!(b instanceof ArrayBuffer) || !b.byteLength) return;
  try {
    if (b.transfer) { b.transfer(0); return; }
    if (!bin) { bin = new MessageChannel().port1; bin.close(); } // before Safari 17.4: sent to nobody
    bin.postMessage(0, [b]);
  } catch {} // then it is up to the garbage collector
}
// A canvas that nobody will look at again: without its pixels.
export function letGo(canvas) { if (canvas) canvas.width = canvas.height = 0; }
