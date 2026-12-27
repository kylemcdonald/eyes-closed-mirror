// One synthetic GNM Body view. Project the output onto the moving fingers.
import fs from 'node:fs';
import { editImage } from '../../providers.mjs';

const base = 'data/gnm/stress';
if (!fs.existsSync(base + '/hand.png')) {
  const prompt = 'Apply a detailed photorealistic natural human skin texture to this exact scan of the BACK of an adult hand with medium tan skin. Precisely preserve the fingers, pose, contour, scale, position, dark plain background and framing. All five fingers visible with natural short unpainted nails, lifelike knuckles, skin creases, pores, fine hair, subtle veins. No jewelry, no writing, no tattoos, no sleeve. Neutral diffuse studio lighting. This is a projection texture so the outline and alignment must be pixel accurate.';
  const result = await editImage('mai-image-2.7-flash', fs.readFileSync(base + '/guide.jpg'), prompt);
  fs.writeFileSync(base + '/hand.png', result.data);
}
