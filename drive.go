package llmx

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"
)

// DriveOptions tunes Drive.
type DriveOptions struct {
	// ExitWhenIdle returns from Drive as soon as no effect can be performed
	// here, instead of waiting for new events. A server driver uses it to
	// free the goroutine; the remaining effects tell it what to wait for.
	ExitWhenIdle bool
	// OnError is called when an executor fails; nil logs nothing. The failure
	// is also recorded in the session as the outcome of the effect.
	OnError func(effect *Effect, err error)
}

// Drive moves a conversation forward: it loads the session, folds the state,
// plans the effects, starts those the executors can perform and starts over
// whenever one of them finishes or the session changes, without waiting for
// the others: an approved call runs while a slow one of the same reply is
// still going. An effect never runs twice at once, and at most one model call
// is in flight. When nothing can be performed here it waits for new events or
// for the next background call to be due, or returns when ExitWhenIdle is
// set. It returns only after the effects it started have finished. Several
// drivers may drive one session at once: outcomes have deterministic IDs, so
// the session keeps one copy whoever appends first.
//
// For tools using RunOnce, drivers sharing a session pointer also defer to
// the live claimant's outcome. Across processes or session handles the host
// must coordinate ownership (e.g. with a lease) before recovering a call:
// a persisted claim alone cannot distinguish a live driver from a lost one.
//
// An interrupt input appended while effects run cancels them, and what comes
// next is planned once all of them have returned.
func Drive(ctx context.Context, sess Session, agent *Agent, opts DriveOptions, execs ...Executor) ([]Effect, error) {
	if err := agent.Validate(); err != nil {
		return nil, err
	}
	if sess == nil {
		return nil, fmt.Errorf("session is nil")
	}
	d := &driver{ctx: ctx, sess: sess, opts: opts, running: map[string]bool{}, done: make(chan string)}
	defer d.stop(nil)
	seen := int64(0) // the seq the running effects were last checked against
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		tailCtx, stopTail := context.WithCancel(ctx)
		tail := sess.Tail(tailCtx)
		events, seq, err := sess.Load(ctx)
		if err != nil {
			if len(d.running) == 0 {
				stopTail()
				return nil, err
			}
			// What runs may still succeed: load again at the next change
			// instead of spinning on a failure.
			d.wait(tail, nil)
			stopTail()
			continue
		}
		state := Fold(events)
		state.Seq = seq
		if len(d.running) > 0 && interruptedSince(state, seen) {
			stopTail()
			d.stop(ErrToolInterrupted)
			continue
		}
		seen = seq
		effects := Plan(state, agent)
		for _, effect := range effects {
			if exec := pick(execs, &effect); exec != nil {
				d.start(state, effect, exec)
			}
		}
		if len(d.running) == 0 && opts.ExitWhenIdle {
			stopTail()
			return effects, nil
		}
		due, stopTimer := nextDue(effects)
		idle := len(d.running) == 0
		d.wait(tail, due)
		stopTimer()
		stopTail()
		if idle && ctx.Err() != nil {
			return effects, ctx.Err()
		}
	}
}

// interruptedSince reports whether an interrupt input arrived after seq.
func interruptedSince(s *State, seq int64) bool {
	for _, event := range slices.Backward(s.Events) {
		if event.Seq > seq && event.Input != nil && event.Input.Mode == InputInterrupt {
			return true
		}
	}
	return false
}

// driver holds the effects one Drive has in flight. Only the goroutine of
// Drive uses it; the effects report on done.
type driver struct {
	ctx     context.Context
	sess    Session
	opts    DriveOptions
	running map[string]bool // key of each effect in flight -> is a model call
	done    chan string

	// runCtx is what the effects run with, until an interrupt cancels it.
	runCtx context.Context
	cancel context.CancelCauseFunc
}

// start performs the effect unless it is in flight already. A model call is
// named after the seq it answers, so an event appended meanwhile would plan
// it under another name: one at a time.
func (d *driver) start(state *State, effect Effect, exec Executor) {
	key := effect.ID
	if effect.CallTool != nil && effect.CallTool.Answer != nil {
		// The answer may come from elsewhere while a HumanExecutor here is
		// still asking for it.
		key += ":answered"
	}
	if _, running := d.running[key]; running {
		return
	}
	if effect.CallModel != nil {
		for _, model := range d.running {
			if model {
				return
			}
		}
	}
	if d.runCtx == nil {
		d.runCtx, d.cancel = context.WithCancelCause(d.ctx)
	}
	d.running[key] = effect.CallModel != nil
	runCtx, stop := context.WithCancel(d.runCtx)
	go func() {
		defer func() { d.done <- key }()
		defer stop()
		d.run(runCtx, state, &effect, exec)
	}()
}

// run performs one effect and appends its outcome.
func (d *driver) run(ctx context.Context, state *State, effect *Effect, exec Executor) {
	effectCtx := ctx
	var run *toolRun
	if effect.CallTool != nil {
		run = &toolRun{session: d.sess, callID: effect.CallTool.Call.ID}
		defer run.finish()
		effectCtx = context.WithValue(ctx, toolRunKey{}, run)
	}
	outcome := perform(effectCtx, state, effect, exec, d.opts.OnError)
	if run != nil && run.wait != nil {
		// Let the claimant publish its result, then reload and replan.
		select {
		case <-run.wait:
		case <-ctx.Done():
		}
		return
	}
	if len(outcome) == 0 {
		return
	}
	// The outcome of a canceled effect is recorded all the same.
	if err := d.sess.Append(d.ctx, -1, outcome...); err != nil && !errors.Is(err, ErrConflict) && d.opts.OnError != nil {
		d.opts.OnError(effect, err)
	}
}

// wait blocks until an effect finished, the session changed, a background
// call is due or the context is done.
func (d *driver) wait(tail <-chan struct{}, due <-chan time.Time) {
	select {
	case <-d.ctx.Done():
	case <-tail:
	case <-due:
	case key := <-d.done:
		delete(d.running, key)
	}
	// Whatever finished by now is covered by the same reload.
	for {
		select {
		case key := <-d.done:
			delete(d.running, key)
		default:
			return
		}
	}
}

// stop cancels the effects in flight and waits for them to return.
func (d *driver) stop(cause error) {
	if d.cancel == nil {
		return
	}
	d.cancel(cause)
	for len(d.running) > 0 {
		delete(d.running, <-d.done)
	}
	d.runCtx, d.cancel = nil, nil
}

func pick(execs []Executor, effect *Effect) Executor {
	for _, exec := range execs {
		if exec != nil && exec.Can(effect) {
			return exec
		}
	}
	return nil
}

// perform runs one effect and returns its outcome events. A failed executor
// still yields events, so the conversation never waits on something that
// will not happen: a failed tool answers with its error, a failed model call
// stops the round. Events the executor returned alongside its error are kept
// ahead of the failure.
func perform(ctx context.Context, state *State, effect *Effect, exec Executor, onError func(*Effect, error)) (events []*Event) {
	var err error
	func() {
		defer func() {
			if recovered := recover(); recovered != nil {
				err = fmt.Errorf("executor panic: %v", recovered)
			}
		}()
		events, err = exec.Exec(ctx, state, effect)
	}()
	if err == nil {
		return events
	}
	if onError != nil {
		onError(effect, err)
	}
	switch {
	case effect.CallTool != nil:
		if ctx.Err() != nil {
			err = ErrToolInterrupted
		}
		return append(events, NewToolResultEvent(&ToolResult{
			CallID: effect.CallTool.Call.ID,
			Name:   effect.CallTool.Call.Name,
			Error:  err.Error(),
		}))
	case effect.CallModel != nil:
		if ctx.Err() != nil {
			// Interrupted with nothing received: the interrupt input is
			// planned next and stops the round itself.
			return events
		}
		return append(events, NewStopErrorEvent("stop:error:"+effect.ID, err))
	case effect.Await != nil:
		if ctx.Err() != nil {
			return events
		}
		return append(events, NewToolDoneEvent(&ToolDone{
			CallID: effect.Await.Call.ID,
			Name:   effect.Await.Call.Name,
			Error:  err.Error(),
		}))
	}
	return events
}
