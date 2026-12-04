"""Append-only supervision evidence, suitable for later curated learning datasets."""
import hashlib
import json
from pathlib import Path
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


class CorrectionTrace:
    def __init__(self, root):
        self.root = Path(root)
        self.active = None

    def begin(self, turn, observation, request, records, task):
        self.root.mkdir(parents=True, exist_ok=True)
        folder = self.root / f'turn-{turn:04d}'
        folder.mkdir(exist_ok=False)
        prior = self.active
        self.active = folder
        trace_id = f'{self.root.parent.name}/{folder.name}'
        views = {'agentview': observation.external_rgb, 'left_wrist': observation.wrist_rgb,
                 **observation.additional_rgb}
        images = {}
        for name, image in views.items():
            path = folder / (name+'.png')
            image.save(path)
            images[name] = {'file':path.name, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                            'size_wh':list(image.size)}
        write_json(folder/'input.json', {'schema_version':'piper-correction-trace-v1',
            'trace_id':trace_id,'previous_trace':prior.name if prior else None,
            'time_unix':time.time(),'after_turn':turn,'task':task,
            'observation_id':observation.robot.observation_id,'images':images,
            'measured_state':observation.state,'planning_constraints':observation.planning_constraints,
            'records':records,'learning_status':'unverified_candidate'})
        write_json(folder/'request.json', request)
        return trace_id

    def response(self, response, attempt=1):
        name = 'response.json' if attempt == 1 else f'response-attempt-{attempt:02d}.json'
        write_json(self.active/name, response)

    def record_event(self, event):
        if self.active is None:
            return
        with (self.active/'followup.jsonl').open('a') as f:
            f.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
            f.flush()

    def finish(self, result):
        if self.active is not None:
            self.record_event({'event':'trace_closed','time_unix':time.time(),
                'result':result,'learning_status':'unverified_candidate',
                'note':'A model decision or successful dispatch is not verified task success.'})
