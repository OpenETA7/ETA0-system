"""Piper backend for ETA0's native run/run_request orchestration."""
import argparse
import json
import os
from pathlib import Path
import time

from eta0_run import ChatEndpoint, ExecutorPolicy
from harness import run
from request_harness import DemoLibrary, run_request
from robot_adapters import create_adapter
from rollout_context import HistoryCompactor
from skill_cards import SkillLibrary

EXECUTOR_MODEL = 'eta0-system-fullmix-2500'
XML_EXECUTOR_MODEL = 'qwen38-libero40-success-step1575'
EXECUTOR_MODELS = {EXECUTOR_MODEL, XML_EXECUTOR_MODEL}
UPPER_MODEL = 'deepseek-v4.1-flash-1017'


def validate_model_roles(executor, upper=None):
    if executor.get('model') not in EXECUTOR_MODELS:
        raise ValueError('Piper executor model is not an approved ETA0 checkpoint: '
                         + ', '.join(sorted(EXECUTOR_MODELS)))
    if upper is not None and upper.get('model') != UPPER_MODEL:
        raise ValueError('Piper upper model must be DeepSeek: '+UPPER_MODEL)


def run_native_request(adapter, policy_factory, *, task, output, max_calls=360,
                       max_actions=120, max_attempts=2, wall_seconds=2700,
                       upper_seconds=900, max_upper_calls=8, chat=None, rewrite=False,
                       clarify=False, retrieve=False, library=None, skills=None,
                       skill_ids=(), ask=None, compactor_factory=None, review_every=0):
    """One initialized adapter across all attempts. No resets or provider loops here."""
    def attempt(path, budget, observation, context, number):
        from piper_supervision import PeriodicSupervisor
        reviewer = PeriodicSupervisor(budget.call_upper, budget, task,
            trace_dir=path/'corrections') if review_every else None
        return run(adapter, policy_factory(budget, number), instruction=task,
            action_prompt=adapter.action_prompt, output_dir=path, max_calls=max_calls,
            max_actions=max_actions, max_queries_per_observation=16,
            initial_observation=observation, attempt_context=context, budget=budget,
            context_compactor=compactor_factory(budget) if compactor_factory else None,
            observation_writer=adapter.write_observation, query_backend=adapter,
            prepare_messages=adapter.prepare_messages, should_stop=adapter.should_stop,
            native_finish_feedback=False, periodic_review=reviewer, review_every=review_every)
    return run_request(adapter, goal=task, output=output, execute_attempt=attempt,
        chat=chat, rewrite=rewrite, clarify=clarify, retrieve=retrieve, library=library,
        skills=skills, skill_ids=skill_ids, ask=ask, max_attempts=max_attempts,
        wall_seconds=wall_seconds, upper_seconds=upper_seconds, max_upper_calls=max_upper_calls)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--mode', choices=('request','base'), default='request')
    for feature in ('rewrite','clarify','retrieve'):
        p.add_argument('--'+feature, action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--interactive', action='store_true')
    p.add_argument('--executor-client', type=Path)
    p.add_argument('--upper-config', type=Path)
    p.add_argument('--demo-library', type=Path)
    p.add_argument('--skills-dir', type=Path)
    p.add_argument('--skill', action='append', default=[])
    p.add_argument('--stop-file', type=Path)
    p.add_argument('--max-attempts', type=int, default=2)
    p.add_argument('--max-calls', type=int, default=360)
    p.add_argument('--max-actions','--max-frames', dest='max_actions', type=int, default=120)
    p.add_argument('--max-tokens', type=int, default=32768)
    p.add_argument('--wall-seconds', type=float, default=2700)
    p.add_argument('--upper-seconds', type=float, default=900)
    p.add_argument('--max-upper-calls', type=int, default=8)
    p.add_argument('--review-every', type=int, default=0)
    a = p.parse_args(argv)
    if min(a.max_calls,a.max_actions,a.max_attempts,a.max_tokens,a.wall_seconds,a.max_upper_calls) <= 0 or a.upper_seconds < 0:
        p.error('invalid budgets')
    if a.max_tokens > 65536:
        p.error('max-tokens exceeds the validated 262K profile output budget')
    if a.preflight_only and a.execute:
        p.error('--preflight-only cannot be combined with --execute')
    if a.review_every < 0 or (a.review_every and a.mode != 'request'):
        p.error('--review-every requires request mode and a nonnegative interval')
    a.source,a.config,a.output = a.source.resolve(),a.config.resolve(),a.output.resolve()
    if not a.config.is_file():
        p.error('config does not exist')
    from robot_adapters.source import verify_source
    verify_source(a.source)
    rewrite = (a.rewrite is not False) if a.mode == 'request' else False
    clarify = (a.clarify is not False) if a.mode == 'request' else False
    retrieve = (bool(a.demo_library) if a.retrieve is None else a.retrieve) if a.mode == 'request' else False
    if retrieve and not a.demo_library:
        p.error('--retrieve requires --demo-library')
    if a.skill and not a.skills_dir:
        p.error('--skill requires --skills-dir')
    upper = lower = None
    if not a.preflight_only:
        cfg = json.loads(a.executor_client.read_text()) if a.executor_client else {
            'base_url':os.environ.get('ETA0_BASE_URL','http://127.0.0.1:18840').rstrip('/').removesuffix('/v1')+'/v1',
            'model':os.environ.get('ETA0_MODEL','eta0-system-fullmix-2500'),
            'api_key':Path(os.environ['ETA0_KEY_FILE']).expanduser().read_text().strip()}
        validate_model_roles(cfg)
        lower = ChatEndpoint(cfg['base_url'],cfg['model'],cfg['api_key'],
                             time.monotonic()+a.wall_seconds, direct=True,
                             allowed_models=[cfg['model']])
        if rewrite or clarify or retrieve or a.skills_dir or a.review_every:
            if not a.upper_config:
                p.error('upper features require --upper-config; use --mode base for 27B-only')
            u = json.loads(a.upper_config.expanduser().read_text())
            validate_model_roles(cfg, u)
            upper = ChatEndpoint(u['base_url'],u['model'],u['api_key'],
                                 time.monotonic()+a.upper_seconds, retries=4,
                                 allowed_models=[UPPER_MODEL])
    library = DemoLibrary(a.demo_library) if retrieve else None
    skills = SkillLibrary(a.skills_dir) if a.skills_dir else None
    a.output.mkdir(parents=True,exist_ok=False)
    if lower:
        (a.output/'model_roles.json').write_text(json.dumps({
            'executor':lower.model, 'upper':upper.model if upper else None,
            'entrypoint':'piper_run.run_native_request', 'max_calls':a.max_calls,
            'max_tokens':a.max_tokens, 'review_every':a.review_every}, indent=2)+'\n')
    stop = a.stop_file or a.output/'STOP'
    adapter = create_adapter('piper', source=a.source, config=a.config,
        output=a.output/'hardware', task=a.task, execute=a.execute, stop_file=stop)
    try:
        if a.preflight_only:
            obs = adapter.observe()
            print(json.dumps({'observation_id':obs.robot.observation_id,'views':3,'physical_dispatch':False}))
            return 0
        def policy_factory(budget, number):
            lower.deadline = budget.lower_deadline
            return ExecutorPolicy(lower,(number-1)*a.max_calls,max_tokens=a.max_tokens)
        def compactor_factory(budget):
            return HistoryCompactor(task=a.task,count_tokens=lower.count,
                summarize=lambda messages, attempt, schema: lower.chat(messages,max_tokens=4096),
                threshold=min(190000,262144-a.max_tokens-4096),
                max_model_len=262144,max_output_tokens=a.max_tokens)
        def chat(messages, deadline, **options):
            upper.deadline = deadline
            return upper.chat(messages, **options)
        def ask(question):
            try:
                return input(question+' ')
            except EOFError:
                return None
        if a.mode == 'request':
            result = run_native_request(adapter,policy_factory,task=a.task,
                output=a.output/'rollout', max_calls=a.max_calls,max_actions=a.max_actions,
                max_attempts=a.max_attempts,wall_seconds=a.wall_seconds,upper_seconds=a.upper_seconds,
                max_upper_calls=a.max_upper_calls,chat=chat if upper else None,rewrite=rewrite,
                clarify=clarify,retrieve=retrieve,library=library,skills=skills,skill_ids=a.skill,
                ask=ask if a.interactive else None,compactor_factory=compactor_factory,
                review_every=a.review_every)
        else:
            from executor_led import EpisodeBudget
            budget = EpisodeBudget(a.wall_seconds,0)
            result = run(adapter,policy_factory(budget,1),instruction=a.task,
                action_prompt=adapter.action_prompt,output_dir=a.output/'rollout',
                max_calls=a.max_calls,max_actions=a.max_actions,budget=budget,
                context_compactor=compactor_factory(budget),query_backend=adapter,
                observation_writer=adapter.write_observation,prepare_messages=adapter.prepare_messages,
                should_stop=adapter.should_stop)
        result['success_status'] = adapter.success_status
        (a.output/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
        return 0 if result['reason'] in ('model_finish','native_success') else 1
    finally:
        adapter.close()


if __name__ == '__main__':
    raise SystemExit(main())
