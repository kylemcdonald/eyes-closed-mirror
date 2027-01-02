// The network of eyelids.js on the CPU, beside the page, so that the mirror doesn't stand still while the eyes get closed.
import { reserveLess, startRuntime, startNetwork } from './eyelids.js';

let network;
onmessage = async ({ data: { bytes, input } }) => {
  try {
    if (input) { const y = (await network.run(input)).slice(); postMessage({ y }, [y.buffer]); return; }
    reserveLess(); // for good: nothing else runs in here
    const ort = await startRuntime('wasm').catch((e) => { throw Object.assign(e, { why: 'download' }); });
    network = await startNetwork(ort, bytes, 'wasm');
    postMessage({ n: network.n });
  } catch (e) { postMessage({ error: String(e?.message ?? e), why: e?.why }); }
};
