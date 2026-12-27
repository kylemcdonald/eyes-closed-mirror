import fs from 'node:fs';
import { editImage } from '../../providers.mjs';

const heads = JSON.parse(fs.readFileSync(new URL('heads.json', import.meta.url)));
for (const [name, { description }] of Object.entries(heads)) {
  const dir = 'data/gnm/' + name;
  if (fs.existsSync(dir + '/open.png') || fs.existsSync(dir + '/open.jpg')) continue;
  const prompt = `Apply a photographic skin texture to this 3D scan of ${description}. Turn the artificial material into a real, natural-looking face. This will be used as a precise projection texture map. Keep the exact framing, scale, proportions, expression, eye positions, outline, and dark plain background of the reference. Keep both eyes open, looking directly ahead. Match both eyelid contours and the mouth position precisely. Add very realistic fine detail, pores, eyebrows, eyelashes, lip texture, iris detail, natural skin variation. Completely shaved smooth bald scalp, no glasses, no jewelry, no clothing visible. Very soft, diffuse even studio illumination. No text or borders.`;
  const result = await editImage('mai-image-2.7-flash', fs.readFileSync(dir + '/guide.jpg'), prompt);
  fs.writeFileSync(dir + (result.mime === 'image/png' ? '/open.png' : '/open.jpg'), result.data);
  console.log(name, result.mime, result.ms, result.data.length);
}
