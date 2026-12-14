// One process per router, private stdin/stdout only. The model emits pronunciations.
// No caller text or diagnostics are written to logs.
'use strict';
const fs = require('node:fs');
const readline = require('node:readline');
const init = require('./mecari_wasm_wrapper.js');
const model = 'mecari_prons';

function check(status) {
  try {
    if (!status.ok) throw new Error('Mecari status');
  } finally { status.delete(); }
}

function analyze(engine, text) {
  const result = engine.analyze(model, text);
  try {
    if (!result.ok) throw new Error('Mecari analysis');
    const value = result.value;
    try {
      if (value.hasPitchAccent) throw new Error('Unexpected pitch model');
      const vector = value.tokens;
      try {
        const tokens = [];
        for (let i = 0; i < vector.size(); ++i) {
          const t = vector.get(i);
          try {
            const parts = t.pronParts;
            try {
              let reading = '';
              for (let j = 0; j < parts.size(); ++j) {
                const p = parts.get(j);
                if (p.hasAccent) throw new Error('Unexpected pitch data');
                reading += p.pronunciation;
              }
              tokens.push([t.leadingWhitespace, t.surface, reading]);
            } finally { parts.delete(); }
          } finally { t.delete(); }
        }
        return tokens;
      } finally { vector.delete(); }
    } finally { value.delete(); }
  } finally { result.delete(); }
}

async function main() {
  process.title = 'omnivoice-mecari';
  const m = await init();
  const engine = new m.MecariWebDemoEngine();
  const d = new m.StreamingXzDecompressor();
  const data = fs.readFileSync(model + '.bin.xz');
  const ptr = m.AllocBuffer(data.length);
  if (!ptr) throw new Error('Allocation');
  try {
    m.HEAPU8.set(data, ptr);
    check(d.feedChunkPtr(ptr, data.length));
    check(engine.loadModelFromDecompressor(model, d));
  } finally { m.FreeBuffer(ptr); d.delete(); }

  // Exercise the slow first occurrence of 般 before the public port is ready.
  analyze(engine, '一般口座をご利用ですか。');
  analyze(engine, '受付時間は9:00から17:30までです。5G回線でお使いください。');
  const date = analyze(engine, '毎月1日に引き落とされます。');
  const time = analyze(engine, 'あと10分ほどお待ちください。');
  const reading = ts => ts.map(t => t[2]).join('');
  if (!reading(date).includes('ついたち') || !reading(time).includes('じゅっぷん'))
    throw new Error('Pronunciation self-test');
  process.stdout.write('ready\n');
  const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  for await (const line of input) {
    const s = JSON.parse(line);
    if (typeof s !== 'string' || s.length > 1024) throw new Error('Protocol');
    process.stdout.write(JSON.stringify(analyze(engine, s)) + '\n');
  }
  engine.delete();
}
main().catch(() => process.exit(1));
