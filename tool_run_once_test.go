package llmx

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
)

func TestToolRunOnceEvent(t *testing.T) {
	run := &ToolRunOnce{CallID: "a"}
	event := NewToolRunOnceEvent(run)
	run.CallID = "changed"
	clone := event.Clone()
	clone.ToolRunOnce.CallID = "changed"
	data, err := json.Marshal(event)
	if err != nil || string(data) != `{"id":"toolrunonce:a","toolRunOnce":{"callId":"a"}}` {
		t.Fatalf("encoded event = %s, err = %v", data, err)
	}
	var restored Event
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	if err := restored.Validate(); err != nil || !reflect.DeepEqual(&restored, event) {
		t.Fatalf("restored = %+v, err = %v", restored, err)
	}
	mixed := event.Clone()
	mixed.ToolAnswer = &ToolAnswer{CallID: "a"}
	for _, invalid := range []*Event{clone, mixed, NewToolRunOnceEvent(&ToolRunOnce{})} {
		if err := invalid.Validate(); err == nil {
			t.Fatalf("accepted invalid event: %+v", invalid)
		}
	}

	events := numbered(input("q", InputQueue, "write"), reply(1, "", call("a", "save")), &restored)
	before, after := Fold(events[:2]), Fold(events)
	// Only the record of the claim differs.
	if after.Pending[0].ClaimedAt == 0 {
		t.Fatal("claim not recorded")
	}
	after.Pending[0].ClaimedAt = 0
	if after.Seq != 3 || len(after.Events) != 3 || len(after.Pending) != 1 ||
		!reflect.DeepEqual(before.Pending, after.Pending) || !reflect.DeepEqual(before.KV, after.KV) ||
		!reflect.DeepEqual(BuildMessages(before), BuildMessages(after)) {
		t.Fatalf("claim changed the conversation: %+v", after)
	}
}

func driveSave(t *testing.T, session Session, invoke ToolInvoker) []*Event {
	t.Helper()
	exec := ToolExecutor(&Tool{Name: "save", Invoker: invoke})
	if _, err := Drive(t.Context(), session, testAgent, DriveOptions{ExitWhenIdle: true}, exec); err != nil {
		t.Fatal(err)
	}
	events, _, err := session.Load(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	return events
}

func TestRunOnceAfterConfirmation(t *testing.T) {
	for _, tc := range []struct {
		name           string
		allow, protect bool
	}{
		{"denied", false, true},
		{"approved", true, true},
		{"unprotected", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session := NewMemorySession(input("q", InputQueue, "write"), reply(1, "", call("a", "save")))
			invoke := func(ctx ToolContext, _ string) (any, error) {
				if ctx.Answer() == nil {
					return &Ask{}, nil
				}
				if ctx.Answer().Result["ok"] != true {
					return "denied", nil
				}
				if tc.protect {
					if err := ctx.RunOnce(); err != nil {
						return nil, err
					}
					// At the side effect, the claim must already be durable on its own.
					events, seq, err := session.Load(ctx)
					if err != nil || seq != 5 || events[4].ToolRunOnce == nil {
						t.Errorf("before write: events = %v, err = %v", eventIDs(events), err)
					}
					if err := ctx.RunOnce(); !errors.Is(err, ErrConflict) {
						t.Errorf("second claim = %v", err)
					}
				}
				return "saved", nil
			}
			want := []string{"q", ReplyID(1), ToolAskID("a")}
			if got := eventIDs(driveSave(t, session, invoke)); !slices.Equal(got, want) {
				t.Fatalf("before confirmation = %v", got)
			}
			answer := NewToolAnswerEvent(&ToolAnswer{CallID: "a", Result: map[string]any{"ok": tc.allow}})
			if err := session.Append(t.Context(), -1, answer); err != nil {
				t.Fatal(err)
			}
			want = append(want, answer.ID)
			if tc.allow && tc.protect {
				want = append(want, ToolRunOnceID("a"))
			}
			want = append(want, ToolResultID("a"))
			events := driveSave(t, session, invoke)
			if got := eventIDs(events); !slices.Equal(got, want) || events[len(events)-1].ToolResult.Error != "" {
				t.Fatalf("after confirmation = %v, want %v", got, want)
			}
		})
	}
}

func TestRunOnceRecovery(t *testing.T) {
	// One call lost its result, another never started and a third completed.
	session := NewMemorySession(
		input("q", InputQueue, "write"),
		reply(1, "", call("a", "save"), call("b", "save"), call("c", "save")),
		NewToolRunOnceEvent(&ToolRunOnce{CallID: "a"}),
		NewToolRunOnceEvent(&ToolRunOnce{CallID: "c"}), result("c", "done"),
	)
	var attempts, writes atomic.Int32
	invoke := func(ctx ToolContext, _ string) (any, error) {
		attempts.Add(1)
		if err := ctx.RunOnce(); err != nil {
			return nil, err
		}
		writes.Add(1)
		return ctx.Call().ID, nil
	}
	events := driveSave(t, session, invoke)
	driveSave(t, NewMemorySession(events...), invoke)
	results := map[string]*ToolResult{}
	for _, event := range events {
		if r := event.ToolResult; r != nil {
			results[r.CallID] = r
		}
	}
	if attempts.Load() != 2 || writes.Load() != 1 || len(events) != 8 || len(results) != 3 ||
		!strings.Contains(results["a"].Error, "result unknown") || results["b"].Value != "b" || results["c"].Value != "done" {
		t.Fatalf("attempts = %d, writes = %d, events = %v, results = %+v", attempts.Load(), writes.Load(), eventIDs(events), results)
	}
}

type failFirstAppendSession struct {
	*MemorySession
	eventID string
	failed  atomic.Bool
}

func (s *failFirstAppendSession) Append(ctx context.Context, seq int64, events ...*Event) error {
	if len(events) > 0 && events[0].ID == s.eventID && s.failed.CompareAndSwap(false, true) {
		return errors.New("append failed")
	}
	return s.MemorySession.Append(ctx, seq, events...)
}

func TestRunOnceAppendFailures(t *testing.T) {
	for _, tc := range []struct {
		failID    string
		writes    int
		wantError string
	}{
		{ToolRunOnceID("a"), 0, "append failed"},
		{ToolResultID("a"), 1, "result unknown"},
	} {
		t.Run(tc.failID, func(t *testing.T) {
			session := &failFirstAppendSession{
				MemorySession: NewMemorySession(input("q", InputQueue, "write"), reply(1, "", call("a", "save"))),
				eventID:       tc.failID,
			}
			writes := 0
			events := driveSave(t, session, func(ctx ToolContext, _ string) (any, error) {
				if err := ctx.RunOnce(); err != nil {
					return nil, err
				}
				writes++
				return "saved", nil
			})
			last := events[len(events)-1].ToolResult
			if writes != tc.writes || last == nil || !strings.Contains(last.Error, tc.wantError) {
				t.Fatalf("writes = %d, events = %v, result = %+v", writes, eventIDs(events), last)
			}
		})
	}
}

func TestRunOnceRequiresSession(t *testing.T) {
	if err := (&toolContext{Context: t.Context(), call: call("a", "save")}).RunOnce(); err == nil {
		t.Fatal("claim succeeded without a session")
	}
}

func TestRunOnceAfterCompaction(t *testing.T) {
	c := &conversation{t: t}
	c.add(input("q", InputQueue, "write"), reply(1, "", call("a", "save")))
	c.add(NewToolRunOnceEvent(&ToolRunOnce{CallID: "a"}), result("a", "saved"))
	c.model(true, nil, &Reply{Text: "done"})
	if slices.Contains(eventIDs(c.state().Events), ToolRunOnceID("a")) {
		t.Fatal("claim leaked into the compacted conversation")
	}
	// A stale executor must still lose to the original claim in storage.
	session := NewMemorySession(c.events...)
	err := session.Append(t.Context(), -1, NewToolRunOnceEvent(&ToolRunOnce{CallID: "a"}))
	if !errors.Is(err, ErrConflict) {
		t.Fatalf("claim after compaction = %v", err)
	}
}

func TestRunOnceConcurrentDriversKeepClaimantResult(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		session := NewMemorySession(input("q", InputQueue, "write"), reply(1, "", call("a", "save")))
		release := make(chan struct{})
		var writes atomic.Int32
		exec := ToolExecutor(&Tool{Name: "save", Invoker: func(ctx ToolContext, _ string) (any, error) {
			if err := ctx.RunOnce(); err != nil {
				return nil, err
			}
			writes.Add(1)
			<-release
			return "saved", nil
		}})
		drive := func() {
			if _, err := Drive(t.Context(), session, testAgent, DriveOptions{ExitWhenIdle: true}, exec); err != nil {
				t.Error(err)
			}
		}
		go drive()
		synctest.Wait()
		go drive()
		synctest.Wait()
		events, _, _ := session.Load(t.Context())
		if len(events) != 3 || events[2].ToolRunOnce == nil {
			t.Errorf("competing driver published an outcome early: %v", eventIDs(events))
		}
		// The same call ID in another session is independent.
		other := NewMemorySession(input("q", InputQueue, "write"), reply(1, "", call("a", "save")))
		saved := driveSave(t, other, func(ctx ToolContext, _ string) (any, error) {
			return "independent", ctx.RunOnce()
		})
		if len(saved) != 4 || saved[3].ToolResult.Value != "independent" {
			t.Errorf("independent session = %v", eventIDs(saved))
		}
		close(release)
		synctest.Wait()
		events, _, _ = session.Load(t.Context())
		if writes.Load() != 1 || len(events) != 4 || events[3].ToolResult == nil || events[3].ToolResult.Value != "saved" {
			t.Fatalf("writes = %d, events = %v", writes.Load(), eventIDs(events))
		}
	})
}
