import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASES } from '../src/conformance/cases.ts';
import { SUBJECTS } from '../src/conformance/subjects.ts';
import { checkCase } from '../src/conformance/suite.ts';

for (const subject of SUBJECTS) {
  describe(subject.name, { concurrency: 4 }, () => {
    for (const test of CASES) {
      it(test.title, async () => {
        const { passed, reason } = await checkCase(subject, test);
        assert.ok(passed, reason);
      });
    }
  });
}
