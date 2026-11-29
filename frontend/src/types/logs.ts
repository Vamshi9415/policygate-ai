// Mirrors backend.policy.models.DecisionOutcome (lowercased by api/logs.ts).
export type DecisionOutcome =
  | 'allowed'
  | 'blocked'
  | 'rewritten'
  | 'pending_approval'
  | 'approved'
  | 'rejected'
  | 'approval_timed_out'
  | 'budget_exceeded';

export interface LogEntry {
  conversation_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  outcome: string;
  timestamp: string;
  execution_time_ms: number;
  rewritten_arguments?: Record<string, unknown> | null;
  reason?: string | null;
  matched_rule_id?: string | null;
  engine_failure: boolean;
}
