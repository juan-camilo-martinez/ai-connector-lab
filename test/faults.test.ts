import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASES } from '../src/conformance/cases.ts';
import { SUBJECTS } from '../src/conformance/subjects.ts';
import { checkCase } from '../src/conformance/suite.ts';
import { FAULTS, broken } from '../src/faults/faults.ts';

describe('the suite catches a connector that', { concurrency: 4 }, () => {
  for (const fault of FAULTS) {
    it(fault.name, async () => {
      const test = CASES.find(({ id }) => id === fault.caughtBy);
      assert.ok(test, `no case is called ${fault.caughtBy}`);
      const results = await Promise.all(SUBJECTS.map((subject) => checkCase(broken(subject, fault), test)));
      const missed = SUBJECTS.filter((_, at) => results[at]?.passed).map(({ name }) => name);
      assert.deepEqual(missed, [], `passed "${test.title}" while broken`);
    });
  }
});
