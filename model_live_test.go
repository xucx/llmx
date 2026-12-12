package llmx

import (
	"context"
	"testing"
)

func TestStartActivityPairsIndependentIDs(t *testing.T) {
	var frames []*Activity
	ctx := &modelContext{Context: t.Context(), sink: func(_ context.Context, frame *LiveFrame) {
		frames = append(frames, frame.Activity)
	}}
	first := ctx.StartActivity("compacting")
	second := ctx.StartActivity("compacting")
	first()
	first()
	second()
	if len(frames) != 4 {
		t.Fatalf("got %d frames, want two starts and two ends", len(frames))
	}
	for i, start := range frames[:2] {
		end := frames[i+2]
		if start.ID == "" || start.Type != "compacting" || start.Status != "started" ||
			*end != (Activity{ID: start.ID, Type: start.Type, Status: "ended"}) {
			t.Fatalf("invalid activity pair: %+v %+v", start, end)
		}
	}
	if frames[0].ID == frames[1].ID {
		t.Fatal("overlapping activities shared an ID")
	}
	(&modelContext{}).StartActivity("compacting")()
}

func TestDeltaSinkFiltersActivities(t *testing.T) {
	var got []*Delta
	var opts modelOptions
	WithDeltaSink(func(_ context.Context, d *Delta) { got = append(got, d) })(&opts)
	ctx := &modelContext{Context: t.Context(), sink: opts.sink}
	end := ctx.StartActivity("compacting")
	delta := &Delta{ReplyID: "reply:1", Attempt: "a", Text: "hello"}
	opts.sink(ctx, &LiveFrame{Delta: delta})
	end()
	if len(got) != 1 || got[0] != delta {
		t.Fatalf("received %v, want only the reply snapshot", got)
	}
}
