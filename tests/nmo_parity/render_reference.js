const { chromium } = require('playwright');
const fs = require('fs'), path = require('path'), http = require('http');
const site = process.argv[2], inDir = process.argv[3], outFile = process.argv[4];
const durl = f => 'data:image/png;base64,' + fs.readFileSync(path.join(inDir, f)).toString('base64');
const W = 40, H = 24;
const dz = (s, l) => 1.0 / s * (1.0 + Math.pow(2.0, l));
const blur = s => [s / W / 5, s / H / 5];
const cases = {
  normal_default: ['NormalMapShader', {type:0, dz:dz(2.5,7), dimensions:[W,H,0], heightOffset:0}, {tHeightMap:'height.png'}, null],
  normal_scharr_half: ['NormalMapShader', {type:1, dz:dz(1.0,5), dimensions:[W,H,0], heightOffset:1, invertR:-1}, {tHeightMap:'height.png'}, null],
  normal_inv: ['NormalMapShader', {type:0, dz:dz(4,6), dimensions:[W,H,0], heightOffset:0, invertG:-1, invertH:-1}, {tHeightMap:'colour.png'}, null],
  normal_blur: ['NormalMapShader', {type:0, dz:dz(2.5,7), dimensions:[W,H,0], heightOffset:0}, {tHeightMap:'height.png'}, blur(-8)],
  normal_sharp: ['NormalMapShader', {type:0, dz:dz(2.5,7), dimensions:[W,H,0], heightOffset:0}, {tHeightMap:'height.png'}, blur(5)],
  pictures: ['NormalMapFromPicturesShader', {dz:dz(2.5,7), dimensions:[W,H,0], heightOffset:0}, {tAbove:'above.png',tLeft:'left.png',tRight:'right.png',tBelow:'below.png'}, null],
  pic_height: ['NormalToHeightShader', {}, {tAbove:'above.png',tLeft:'left.png',tRight:'right.png',tBelow:'below.png'}, null],
  disp_default: ['NMO_DisplacementShader', {contrast:-0.5, invert:0, flipY:0}, {tHeight:'height.png'}, null],
  disp_inv: ['NMO_DisplacementShader', {contrast:0.4, invert:1, flipY:0}, {tHeight:'height.png'}, blur(-6)],
  ao_default: ['NMO_AmbientOcclusionShader', {range:1, strength:0.5, mean:1, level:1, invert:0, flipY:0}, {tHeight:'height.png'}, null],
  ao_tuned: ['NMO_AmbientOcclusionShader', {range:0.4, strength:0.8, mean:0.6, level:1, invert:1, flipY:0}, {tHeight:'height.png'}, blur(4)],
  spec_default: ['NMO_SpecularShader', {range:1, strength:1, mean:1, falloff:1, invert:0, flipY:0}, {tHeight:'height.png'}, null],
  spec_no: ['NMO_SpecularShader', {range:0.3, strength:0.7, mean:0.5, falloff:0, invert:1, flipY:0}, {tHeight:'height.png'}, null],
  spec_sq: ['NMO_SpecularShader', {range:0.5, strength:0.9, mean:0.8, falloff:2, invert:0, flipY:0}, {tHeight:'height.png'}, blur(-3)],
};
(async () => {
  const srv = http.createServer((q, r) => { const f = path.join(site, q.url === '/' ? 'index.html' : q.url); r.end(fs.readFileSync(f)); }).listen(8765, "127.0.0.1");
  const b = await chromium.launch({args:['--use-gl=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
  const p = await b.newPage(); p.on('console', m => console.log('page:', m.text()));
  await p.goto('http://127.0.0.1:8765/');
  const res = {};
  for (const [k, [sh, u, t, vh]] of Object.entries(cases)) {
    const texs = {}; for (const n in t) texs[n] = durl(t[n]);
    res[k] = await p.evaluate(([sh,u,texs,vh,W,H]) => run(sh,u,texs,W,H,vh), [sh,u,texs,vh,W,H]);
    console.log(k, res[k].slice(0,8));
  }
  fs.writeFileSync(outFile, JSON.stringify({W, H, cases: Object.fromEntries(Object.entries(cases).map(([k,v])=>[k,{shader:v[0],uniforms:v[1],textures:v[2],blur:v[3]}])), pixels: res}));
  await b.close(); srv.close();
})();
