"""Observe an evaluated epoch, keeping its identity separate from the next update."""
def observe(gate, models, opts, epoch, monitor_pp, activity, quartet, history):
    if epoch in history or (epoch and epoch-1 not in history) or epoch!=gate.epoch+int(epoch!=0):
        raise ValueError("noncontiguous epoch history")
    def lr():
        values={g["lr"] for o in opts for g in o.param_groups}
        if len(values)!=1: raise ValueError("mixed learning rates")
        return values.pop()
    before=lr()
    event=gate.observe(models,opts,epoch,monitor_pp,activity) if epoch else "initial_control_not_offered"
    history[epoch]=quartet
    restored=event=="restore_and_reduce"
    parent=gate.anchor_epoch if restored else epoch
    return dict(event=event,champion=gate.anchor_epoch,wait_lr=gate.waits,wait_es=gate.es_waits,
                lr=lr(),evaluated_lr=before,restored=restored,evaluated_quartet=quartet,
                next_weights_epoch=parent,next_weights_quartet=history[parent],timeline_epoch=epoch)
