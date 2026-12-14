import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { CampaignDetailState } from '../../stores/campaignStore'
import { projectCampaignOutcome } from '../autoresearch/campaignOutcomeModel'
import { ExperimentJournal } from './ExperimentJournal'

test('shows a recorded baseline crash without inventing a numerical comparison', () => {
  const detail = {
    campaign: { status: 'paused' },
    proposals: [],
    studies: [],
    attempts: [
      {
        attempt_id: 'baseline-attempt',
        attempt_number: 1,
        stage: 'development_evaluation',
        status: 'failed',
        updated_at: '2026-01-01T00:00:00Z'
      }
    ],
    lossByAttempt: {},
    ledger: {
      projects: [],
      autoresearch: {
        state: { latest_decision: 'crash', reason_code: 'campaign_paused' },
        outcomes: [
          {
            result: {
              result_id: 'baseline-result',
              role: 'baseline',
              provenance: 'real',
              outcome: 'crashed',
              metric_value: null,
              attempt_ids: ['baseline-attempt'],
              evidence_references: []
            },
            decision: { decision: 'crash', reason_code: 'execution_failed' }
          }
        ]
      }
    }
  } as unknown as CampaignDetailState

  const outcome = projectCampaignOutcome(detail)
  assert.equal(outcome, null)
  const markup = renderToStaticMarkup(createElement(ExperimentJournal, { detail, outcome }))
  assert.match(markup, /1 recorded/)
  assert.ok(markup.includes('>failed</span>'))
  assert.ok(markup.includes('<h3>crash</h3>'))
  assert.match(markup, /campaign_paused/)
  assert.match(markup, /Comparable evaluation evidence has not been recorded yet/)
  assert.doesNotMatch(markup, /Keep, discard, or investigate further/)
  assert.doesNotMatch(markup, /Baseline retained|Candidate kept|<th>Metric/)
})
