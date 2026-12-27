import assert from 'node:assert/strict';
import test from 'node:test';
import { KINDS, newPair, requestKind } from '../lib/archive.js';

const origin = 'https://mirror.invalid';
function classify(kind, page = '/', headers = {}) {
  const url = new URL('/api/edit', origin);
  if (kind) url.searchParams.set('kind', kind);
  return requestKind(url, new Headers({ origin, referer: origin + page, ...headers }));
}

test('only the two archive categories are written, with uncertain inputs excluded from the user sample', () => {
  assert.deepEqual(KINDS, ['user-submitted', 'testing']);
  for (const kind of KINDS) assert.equal(newPair('model', kind).meta.kind, kind);
  for (const kind of ['early', 'capture', 'normal', 'test', 'other', null, undefined]) {
    assert.equal(newPair('model', kind).meta.kind, 'testing');
  }
});

test('live page distinguishes camera submissions from old demo captures regardless of shutter timing', () => {
  for (const kind of ['user-submitted', 'capture', 'early']) {
    assert.equal(classify(kind), 'user-submitted');
    assert.equal(classify(kind, '/?test=0&debug=false'), 'user-submitted');
    for (const page of ['/?demo=synthetic-3&debug=true&gen=api', '/?demo=synthetic-1', '/?bench=30', '/?test=1', '/?debug=true']) {
      assert.equal(classify(kind, page), 'testing');
    }
    assert.equal(classify(kind, '/', { 'user-agent': 'HeadlessChrome/120' }), 'testing');
  }
});

test('manual tests, restricted referrers and non-browser API calls stay separated', () => {
  assert.equal(classify('testing'), 'testing');
  assert.equal(classify(null), 'testing');
  assert.equal(classify('user-submitted', '/', { referer: '' }), 'user-submitted');
  assert.equal(classify('testing', '/', { referer: '' }), 'testing');
  assert.equal(classify('capture', '/', { referer: '' }), 'testing');
  assert.equal(classify('user-submitted', '/', { referer: 'invalid' }), 'testing');
  assert.equal(classify('user-submitted', '/', { referer: 'https://other.invalid/' }), 'testing');
  assert.equal(requestKind(new URL(origin + '/api/edit?kind=user-submitted'), new Headers()), 'testing');
});
