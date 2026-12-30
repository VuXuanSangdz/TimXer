// node --test tests/call-voice.test.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const {TurnDetector, combine} = require('../app/frontend/call-voice.js');

function feed(detector, frames, level) {
  const data = Float32Array.from({length:detector.rate / 50}, (_, i) => i % 2 ? level : -level);
  const clips = [];
  for (let i = 0; i < frames; i++) {
    const pcm = detector.push(data);
    if (pcm) clips.push(pcm);
  }
  return clips;
}

test('room noise, a click and a short sound never send a turn', () => {
  const detector = new TurnDetector(48000);
  for (const [frames, level] of [[500,.002],[2,.08],[90,0],[5,.05],[80,0]]) {
    assert.deepEqual(feed(detector, frames, level), []);
  }
  assert.equal(detector.speaking, false);
  assert.ok(detector.duration <= .35);
});

test('keep onset, wait through a pause, emit once per turn, pad very short replies', () => {
  for (const rate of [16000,44100,48000]) {
    const detector = new TurnDetector(rate);
    feed(detector, 50, 0);
    feed(detector, 25, .1);
    assert.ok(detector.speaking);
    assert.deepEqual(feed(detector, 29, 0), []);
    feed(detector, 25, .1);
    const clips = feed(detector, 90, 0);
    assert.equal(clips.length, 1);
    assert.equal(clips[0].filter(x => x !== 0).length, rate);
    assert.equal(detector.speaking, false);
    feed(detector, 10, .05);
    const [yes] = feed(detector, 42, 0);
    assert.ok(yes.length >= .8 * rate && yes.length < 1.5 * rate);
  }
});

test('muting clears partial speech and long turns stay inside the API limit', () => {
  const detector = new TurnDetector(48000);
  feed(detector, 40, .075);
  detector.reset();
  assert.deepEqual(feed(detector, 100, 0), []);
  const [long] = feed(detector, 980, .075);
  assert.ok(long.length > 18 * detector.rate && long.length < 20 * detector.rate);
});

const groups = ['<18','18-29','30-49','50-64','65+'];
const clip = (values, duration_s, warnings = []) => ({
  duration_s, age:{probs:Object.fromEntries(groups.map((g,i) => [g,values[i]])), warnings}
});
const first = clip([.321,.231,.072,.332,.044], 2.5);
const second = clip([.03,.81,.10,.03,.03], 8);
const weak = clip([.90,.02,.03,.03,.02], 1.8, ['Ngắn']);
const winner = combined => groups.reduce((a,b) => combined.age.probs[a] >= combined.age.probs[b] ? a : b);

test('one winner, weighted evidence, no duplicate preview or votes from text', () => {
  const a = combine(null, first);
  const b = combine(a, second);
  assert.equal(winner(a), '50-64');
  assert.equal(a.count, 1);
  assert.equal(winner(b), '18-29');
  assert.equal(b.count, 2);
  assert.equal(b.weight, 7.5);
  assert.ok(Math.abs(b.age.probs['18-29'] - (.231 + 2 * .81) / 3) < 1e-6);
  assert.ok(Math.abs(Object.values(b.age.probs).reduce((s,p) => s+p) - 1) < 1e-6);
  assert.equal(combine(b, null), b);
  assert.equal(combine(b, {age:null}), b);
});

test('a clean clip replaces provisional clips and noisy replies cannot skew it', () => {
  const provisional = combine(null, weak);
  assert.ok(provisional.age.warnings.length);
  const clean = combine(provisional, second);
  assert.equal(clean.count, 1);
  assert.equal(winner(clean), '18-29');
  assert.equal(combine(clean, weak), clean);
});
