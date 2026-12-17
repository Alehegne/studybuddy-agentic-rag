# LangGraph Fundamentals

LangGraph is a framework for building stateful, multi-step AI workflows.

A graph consists of nodes, edges, and shared state.

Nodes are Python functions that perform operations and return state updates.

Edges define the execution flow between nodes.

Conditional edges allow the graph to choose its next node based on
the current state.

A graph can contain loops, which makes it useful for agentic workflows
that need to retry retrieval, evaluate results, or revise queries.

The graph is compiled before execution.
The compiled graph can then be invoked with an initial state.
