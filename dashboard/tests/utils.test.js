import {test} from 'node:test';import assert from 'node:assert/strict';
import {percent,query,metricRows} from '../src/utils.js';
test('metrics and filter encoding preserve meaning',()=>{assert.equal(percent(.934),'93.4%');assert.equal(new URLSearchParams(query({zone:'Zone_1',threshold:.3})).get('threshold'),'0.3');assert.equal(metricRows({test:{decision_tree:{recall:.5}}})[0].name,'decision tree');});
