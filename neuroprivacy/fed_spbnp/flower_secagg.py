"""Run Flower SecAgg+ messages with isolated state in a local protocol harness.

The harness measures serialized message bytes, without network framing. Its
process can access all client state, so use it for protocol verification only.
"""

import math
from types import SimpleNamespace

import numpy as np

from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import secaggplus_mod
from flwr.common import ConfigRecord, Context, RecordDict, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.common import recorddict_compat
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.server import LegacyContext, SimpleClientManager
from flwr.server.strategy import FedAvg
from flwr.server.workflow import SecAggPlusWorkflow
from flwr.server.workflow.constant import MAIN_CONFIGS_RECORD, MAIN_PARAMS_RECORD, Key

from .federated import InProcessAggregate

QUANTIZATION_RANGE = 2**22

class _StatisticClient(NumPyClient):
    def __init__(self, client, clipping_range):
        self.client = client
        self.clipping_range = clipping_range

    def fit(self, parameters, config):
        head, = parameters
        statistic = self.client.statistic(config["query"], head)
        if not np.isfinite(statistic).all() or np.any(np.abs(statistic) > self.clipping_range):
            raise ValueError("Background statistic exceeds the registered quantization range")
        return [statistic], 1, {}

    def app_client(self, context: Context):
        return self.to_client()


class _AggregateStrategy(FedAvg):
    def __init__(self, roster_size, query):
        super().__init__(
            fraction_fit=1.0, fraction_evaluate=0.0,
            min_fit_clients=roster_size, min_available_clients=roster_size,
            accept_failures=False, on_fit_config_fn=lambda _: {"query": query},
        )
        self.roster_size = roster_size
        self.output = None

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != self.roster_size:
            raise RuntimeError("Secure summation did not cover the fixed background roster")
        # SecAggPlusWorkflow replaces every FitRes parameter with the recovered mean.
        self.output, = parameters_to_ndarrays(results[0][1].parameters)
        return results[0][1].parameters, {}


class _LocalGrid:
    def __init__(self, apps, contexts):
        self.apps = apps
        self.contexts = contexts
        self.serialized_bytes = 0
        self.stages = 0

    def send_and_receive(self, messages, timeout=None):
        requests = list(messages)
        if {msg.metadata.dst_node_id for msg in requests} != set(self.apps) or len(requests) != len(self.apps):
            raise RuntimeError("A secure aggregation stage dropped a registered background client")
        self.stages += 1
        replies = []
        for message in requests:
            node_id = message.metadata.dst_node_id
            # Use Flower's serializer to copy shared request records and to count payload bytes.
            proto = message_to_proto(message)
            self.serialized_bytes += proto.ByteSize()
            reply = self.apps[node_id](message_from_proto(proto), self.contexts[node_id])
            proto = message_to_proto(reply)
            self.serialized_bytes += proto.ByteSize()
            replies.append(message_from_proto(proto))
        return replies


class LocalSecAggPlus:
    """Fixed-roster secure aggregation using Flower's real four-stage protocol."""

    def __init__(self, registry, clients, *, clipping_range):
        clients = tuple(clients)
        # Reuse the plaintext simulation's roster checks before constructing protocol nodes.
        InProcessAggregate(registry, clients)
        if len(clients) < 3 or not math.isfinite(clipping_range) or clipping_range <= 0:
            raise ValueError("SecAgg+ requires at least three clients and a positive fixed clipping range")
        if len(clients) >= 2**32 // (QUANTIZATION_RANGE + 1):
            raise ValueError("The fixed roster can overflow the Flower modulus")
        self.registry = registry
        self.quantization_step = 2 * clipping_range / QUANTIZATION_RANGE
        self.serialized_bytes = 0
        self.completed_queries = 0
        self._radius = clipping_range
        self._contexts = {}
        self._apps = {}
        self._manager = SimpleClientManager()
        for node, client in enumerate(clients, 2):
            self._contexts[node] = Context(1, node, {}, RecordDict(), {})
            engine = _StatisticClient(client, clipping_range)
            self._apps[node] = ClientApp(client_fn=engine.app_client, mods=[secaggplus_mod])
            self._manager.register(SimpleNamespace(cid=client.identity, node_id=node))

    def mean(self, query, head):
        if query not in ("gradient", "hessian"):
            raise ValueError("Unsupported secure aggregation query")
        roster_size = len(self.registry.background)
        strategy = _AggregateStrategy(roster_size, query)
        state = RecordDict({
            MAIN_PARAMS_RECORD: recorddict_compat.parameters_to_arrayrecord(ndarrays_to_parameters([head]), True),
            MAIN_CONFIGS_RECORD: ConfigRecord({Key.CURRENT_ROUND: self.completed_queries + 1}),
        })
        server = LegacyContext(Context(1, 1, {}, state, {}), strategy=strategy,
                               client_manager=self._manager)
        protocol = SecAggPlusWorkflow(
            num_shares=1.0, reconstruction_threshold=1.0, max_weight=1.0,
            clipping_range=self._radius, quantization_range=QUANTIZATION_RANGE,
        )
        grid = _LocalGrid(self._apps, self._contexts)
        protocol(grid, server)
        if grid.stages != 4 or strategy.output is None:
            raise RuntimeError("Secure aggregation returned no complete full-roster result")
        self.completed_queries += 1
        self.serialized_bytes += grid.serialized_bytes
        return strategy.output
