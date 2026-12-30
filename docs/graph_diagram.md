# Graph diagram (generated)

Made by `python scripts/export_graph.py` from `src/graph/build.py`; do not edit.
Dotted arrows are choices. The paths are explained in [graph.md](graph.md).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	quick_reply(quick_reply)
	summarize(summarize)
	classify(classify)
	retrieve(retrieve)
	assess(assess)
	rewrite(rewrite)
	router(router)
	generate(generate)
	validate(validate)
	service_status(service_status)
	ticket_lookup(ticket_lookup)
	ticket_draft(ticket_draft)
	approval(approval)
	create_ticket(create_ticket)
	recover(recover)
	finish(finish)
	__end__([<p>__end__</p>]):::last
	__start__ --> quick_reply;
	approval -.-> create_ticket;
	approval -.-> finish;
	assess -.-> finish;
	assess -.-> rewrite;
	assess -.-> router;
	classify -.-> finish;
	classify -.-> recover;
	classify -.-> retrieve;
	classify -.-> service_status;
	classify -.-> ticket_draft;
	classify -.-> ticket_lookup;
	create_ticket -.-> finish;
	create_ticket -.-> recover;
	generate -.-> recover;
	generate -.-> validate;
	quick_reply -.-> classify;
	quick_reply -.-> finish;
	quick_reply -.-> recover;
	quick_reply -.-> summarize;
	recover --> finish;
	retrieve -.-> assess;
	retrieve -.-> recover;
	rewrite -.-> finish;
	rewrite -.-> recover;
	rewrite -.-> retrieve;
	rewrite -.-> router;
	router -.-> generate;
	router -.-> recover;
	service_status -.-> finish;
	service_status -.-> recover;
	summarize -.-> classify;
	summarize -.-> recover;
	ticket_draft -.-> approval;
	ticket_draft -.-> recover;
	ticket_lookup -.-> finish;
	ticket_lookup -.-> recover;
	validate --> finish;
	finish --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
