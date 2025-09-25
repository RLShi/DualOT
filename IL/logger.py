import csv
import datetime
from collections import defaultdict

import numpy as np
import torch
from termcolor import colored
from torch.utils.tensorboard import SummaryWriter

COMMON_TRAIN_FORMAT = [('frame', 'F', 'int'), ('step', 'S', 'int'),
					   ('episode', 'E', 'int'), ('episode_length', 'L', 'int'),
					   ('episode_reward', 'R', 'float'),
					   ('imitation_reward', 'R_i', 'float'),
					   ('buffer_size', 'BS', 'int'), ('fps', 'FPS', 'float'),
					   ('total_time', 'T', 'time')]
COMMON_EVAL_FORMAT = [('frame', 'F', 'int'), ('step', 'S', 'int'),
					  ('episode', 'E', 'int'), ('episode_length', 'L', 'int'),
					  ('episode_reward', 'R', 'float'),
					  ('imitation_reward', 'R_i', 'float'),
					  ('total_time', 'T', 'time')]
COMMON_EXP_FORMAT = [('success_percentage', 'Succ', 'float'),
					 ('episode_reward', 'R', 'float')]

class AverageMeter(object):
	def __init__(self):
		self._sum = 0
		self._count = 0

	def update(self, value, n=1):
		self._sum += value
		self._count += n

	def value(self):
		return self._sum / max(1, self._count)


class MetersGroup(object):
	def __init__(self, csv_file_name, formating):
		self._csv_file_name = csv_file_name
		self._formating = formating
		self._meters = defaultdict(AverageMeter)
		self._csv_file = None
		self._csv_writer = None

	def log(self, key, value, n=1):
		self._meters[key].update(value, n)

	def _prime_meters(self):
		data = dict()
		for key, meter in self._meters.items():
			if key.startswith('train'):
				key = key[len('train') + 1:]
			elif key.startswith('eval'):
				key = key[len('eval') + 1:]
			elif key.startswith('exp_train'):
				key = key[len('exp_train') + 1:]
			elif key.startswith('exp_eval'):
				key = key[len('exp_eval') + 1:]
			else:
				raise NotImplementedError()
			key = key.replace('/', '_')
			data[key] = meter.value()
		return data

	def _remove_old_entries(self, data):
		rows = []
		with self._csv_file_name.open('r') as f:
			reader = csv.DictReader(f)
			for row in reader:
				if 'episode' not in row or float(row['episode']) >= data['episode']:
					break
				rows.append(row)
		with self._csv_file_name.open('w') as f:
			writer = csv.DictWriter(f,
									fieldnames=sorted(data.keys()),
									restval=0.0)
			writer.writeheader()
			for row in rows:
				writer.writerow(row)

	def _dump_to_csv(self, data):
		if self._csv_writer is None:
			should_write_header = True
			if self._csv_file_name.exists():
				self._remove_old_entries(data)
				should_write_header = False

			self._csv_file = self._csv_file_name.open('a')
			self._csv_writer = csv.DictWriter(self._csv_file,
											  fieldnames=sorted(data.keys()),
											  restval=0.0)
			if should_write_header:
				self._csv_writer.writeheader()

		self._csv_writer.writerow(data)
		self._csv_file.flush()

	def _format(self, key, value, ty):
		if ty == 'int':
			value = int(value)
			return f'{key}: {value}'
		elif ty == 'float':
			return f'{key}: {value:.04f}'
		elif ty == 'time':
			value = str(datetime.timedelta(seconds=int(value)))
			return f'{key}: {value}'
		else:
			raise f'invalid format type: {ty}'

	def _dump_to_console(self, data, prefix):
		prefix = colored(prefix, 'yellow' if prefix == 'train' else 'green')
		pieces = [f'| {prefix: <14}']
		for key, disp_key, ty in self._formating:
			value = data.get(key, 0)
			pieces.append(self._format(disp_key, value, ty))
		print(' | '.join(pieces))

	def dump(self, step, prefix, stdout=True):
		if len(self._meters) == 0:
			return
		data = self._prime_meters()
		data['frame'] = step
		self._dump_to_csv(data)
		if stdout:
			self._dump_to_console(data, prefix)
		self._meters.clear()
		return data


class Logger(object):
	def __init__(self, log_dir, use_tb):
		self._log_dir = log_dir
		self._train_mg = MetersGroup(log_dir / 'train.csv',
									formating=COMMON_TRAIN_FORMAT)
		self._eval_mg = MetersGroup(log_dir / 'eval.csv',
									formating=COMMON_EVAL_FORMAT)
		self._exp_train_mg = MetersGroup(log_dir / 'exp_train.csv',
								   	formating=COMMON_EXP_FORMAT)
		self._exp_eval_mg = MetersGroup(log_dir / 'exp_eval.csv',
								  	formating=COMMON_EXP_FORMAT)
		if use_tb:
			self._sw = SummaryWriter(str(log_dir / 'tb'))
		else:
			self._sw = None

	def _try_sw_log(self, key, value, step):
		if self._sw is not None:
			self._sw.add_scalar(key, value, step)

	def log(self, key, value, step, sw_log=True):
		assert key.startswith('train') or key.startswith('eval') or key.startswith('exp_train') or key.startswith('exp_eval')
		if type(value) == torch.Tensor:
			value = value.item()
		if sw_log:
			self._try_sw_log(key, value, step)
		if key.startswith('train'):
			mg = self._train_mg
		elif key.startswith('eval'):
			mg = self._eval_mg
		elif key.startswith('exp_train'):
			mg = self._exp_train_mg
		elif key.startswith('exp_eval'):
			mg = self._exp_eval_mg
		else:
			raise NotImplementedError('There is no logger that records this information!')
		mg.log(key, value)

	def log_metrics(self, metrics, step, ty, sw_log=True):
		for key, value in metrics.items():
			self.log(f'{ty}/{key}', value, step, sw_log)

	def dump(self, step, ty=None, stdout=True):
		if ty is None or ty == 'eval':
			self._eval_mg.dump(step, 'eval', stdout)
		if ty is None or ty == 'train':
			self._train_mg.dump(step, 'train', stdout)
		if ty == 'exp_train':
			data = self._exp_train_mg.dump(step, 'exp_train', stdout)
			if data is not None:
				for key, value in data.items():
					self._try_sw_log(f'exp_train/{key}', value, step)
		if ty == 'exp_eval':
			data = self._exp_eval_mg.dump(step, 'exp_eval', stdout)

	def log_and_dump_ctx(self, step, ty, stdout=True):
		return LogAndDumpCtx(self, step, ty, stdout)


class LogAndDumpCtx:
	def __init__(self, logger, step, ty, stdout):
		self._logger = logger
		self._step = step
		self._ty = ty
		self._stdout = stdout

	def __enter__(self):
		return self

	def __call__(self, key, value, sw_log=True):
		self._logger.log(f'{self._ty}/{key}', value, self._step, sw_log)

	def __exit__(self, *args):
		self._logger.dump(self._step, self._ty, self._stdout)
