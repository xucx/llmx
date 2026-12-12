package compress

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"text/template"
	"time"

	"github.com/Masterminds/sprig/v3"
	"github.com/xucx/gox/logx"
	"github.com/xucx/llmx"
	"github.com/xucx/llmx/internal/utils"
	"github.com/xucx/llmx/types"
)

//go:embed compress_instruction.md
var defaultCompressInstruction string

//go:embed compress_bridge.md
var defaultCompressBridge string

// summaryUserPromptsState is the bridge state key holding, as a JSON string
// list, the newest user prompts the bridge replaced. A later summary expands it
// instead of reading the bridge text, so prompts survive repeated summaries.
// It also tells a bridge from the other messages.
const summaryUserPromptsState = "llmx.compress.userPrompts"

// summaryUserPromptsLimit is how many of the newest replaced user prompts a
// bridge carries verbatim. Older ones only live on in the summary, so the
// bridge stays bounded however many times it is summarized again.
const summaryUserPromptsLimit = 5

// summaryRequest closes the history sent to the summary model, so the model is
// asked for the snapshot instead of continuing the conversation it reads.
const summaryRequest = "Generate the state snapshot of the conversation above now, following your instructions."

// summarySnapshotTag starts the snapshot in the summary model reply; the
// scratchpad before it is dropped from the bridge.
const summarySnapshotTag = "<state_snapshot>"

type Options struct {
	// Ratio is the share of the context window of the model, between zero and
	// one, a context must exceed to be compressed before the model is
	// called. With zero, or a model whose MaxToken is not set, a context is
	// only compressed once the model rejects it as too long.
	Ratio float64
	// SummaryInstruction is the system instruction of the summary call and
	// SummaryBridge the template of the message carrying the summary (see
	// bridgeParams); both have defaults. With SummaryBridgeTag the message
	// is an instruction under that tag instead of plain text.
	SummaryInstruction string
	SummaryBridge      string
	SummaryBridgeTag   string
	// SummaryTimeout limits one summary call; five minutes by default.
	SummaryTimeout time.Duration
}

// New returns an interceptor that keeps a conversation within the context
// window of its model. When the context of a model call grows past
// Options.Ratio, or the model rejects it as too long, the conversation before
// the step the call answers is summarized by the same model, and the call is
// made with the summary in its place.
//
// The compression is recorded as a Compact event next to the reply: from then
// on the summary is what the conversation starts with, for every later call
// and for whoever folds the session. Interceptors registered before this one
// see the messages as they were, those after it the compressed ones.
func New(models *llmx.Models, options Options) llmx.Interceptor {
	if options.SummaryInstruction == "" {
		options.SummaryInstruction = defaultCompressInstruction
	}
	if options.SummaryBridge == "" {
		options.SummaryBridge = defaultCompressBridge
	}
	if options.SummaryTimeout <= 0 {
		options.SummaryTimeout = 5 * time.Minute
	}
	return &interceptor{models: models, options: options}
}

type interceptor struct {
	models  *llmx.Models
	options Options
}

// Compression only saves context, so it never fails the model call: whatever
// goes wrong is logged and the call goes on with the context as it is. Each
// call tries at most once, either ahead of the model or after the model
// rejected the context, so a failing summary is not paid for twice.
func (i *interceptor) InterceptModel(next llmx.ModelHandler) llmx.ModelHandler {
	return func(ctx llmx.ModelContext) (*types.Completion, error) {
		tried := i.due(ctx)
		if tried {
			i.compact(ctx)
		}
		request := ctx.Request()
		completion, err := next(ctx)
		if err == nil || tried || !types.IsContextLengthError(err) {
			return completion, err
		}
		// The interceptors after this one rewrote the request for the call
		// that failed. They get to do it again for the retry, so what is
		// compressed is the request they were handed.
		ctx.SetRequest(request)
		if !i.compact(ctx) {
			return completion, err
		}
		return next(ctx)
	}
}

func (i *interceptor) model(name string) (*llmx.Model, error) {
	if i.models == nil {
		return nil, errors.New("models is nil")
	}
	return i.models.GetModel(name)
}

// due reports whether the context of the call exceeds the share of the model
// window compression is configured to keep it under.
func (i *interceptor) due(ctx llmx.ModelContext) bool {
	request := ctx.Request()
	model, err := i.model(request.Model)
	if err != nil || model.MaxToken <= 0 || i.options.Ratio <= 0 {
		return false
	}
	return contextTokens(ctx.Events(), request) > int64(i.options.Ratio*float64(model.MaxToken))
}

// contextTokens returns the size of the context the request sends. The newest
// model call reported the size of its whole context and reply, so only the
// messages after that reply have to be estimated. Without such a report the
// whole request is estimated.
func contextTokens(events []*llmx.Event, request llmx.ModelRequest) int64 {
	if usage := reportedUsage(events); usage != nil {
		reply := llmx.ReplyID(usage.BaseSeq)
		for index, message := range request.Messages {
			if message.ID == reply {
				return usage.Usage.TotalTokens + estimateTokens(request.Messages[index+1:])
			}
		}
	}
	tokens := estimateTokens(request.Messages)
	if request.Options != nil {
		tokens += utils.EstimateTokens(request.Options.Instructions)
		for _, tool := range request.Options.Tools {
			if data, err := json.Marshal(tool); err == nil {
				tokens += utils.EstimateTokens(string(data))
			}
		}
	}
	return tokens
}

// reportedUsage returns the newest usage that reports a context size, unless
// a compression came after it: the context it measured is gone.
func reportedUsage(events []*llmx.Event) *llmx.Usage {
	for index := len(events) - 1; index >= 0; index-- {
		switch event := events[index]; {
		case event == nil:
		case event.Compact != nil:
			return nil
		case event.Usage != nil && event.Usage.Usage.TotalTokens > 0:
			return event.Usage
		}
	}
	return nil
}

func estimateTokens(messages []*types.Message) int64 {
	var total int64
	for _, message := range messages {
		tokens, _ := message.EstimateTokens()
		total += tokens
	}
	return total
}

// compact summarizes the conversation before the step the call answers and
// puts the summary in its place, in this call and, through the Compact event,
// in every later one. It reports whether it did.
func (i *interceptor) compact(ctx llmx.ModelContext) bool {
	request := ctx.Request()
	end := unansweredStart(request.Messages, ctx.Unanswered())
	history := request.Messages[:end]
	// Nothing to answer would be left, or nothing but the previous summary
	// would be summarized.
	if end == len(request.Messages) || len(history) == 0 || len(history) == 1 && isBridge(history[0]) {
		return false
	}
	model, err := i.model(request.Model)
	if err != nil {
		logx.Warnw("compress fail", "error", err)
		return false
	}
	defer ctx.StartActivity("compacting")()
	bridge, err := i.summarize(ctx, model, request.Messages, end)
	if err != nil {
		logx.Warnw("compress fail", "error", err)
		return false
	}
	// A bridge no shorter than what it replaces saves nothing.
	if estimateTokens([]*types.Message{bridge}) >= estimateTokens(history) {
		return false
	}
	if err := ctx.Compact(bridge); err != nil {
		logx.Warnw("compress fail", "error", err)
		return false
	}
	request.Messages = append([]*types.Message{bridge}, request.Messages[end:]...)
	ctx.SetRequest(request)
	return true
}

// unansweredStart returns the index of the first message of the step the
// call answers, or len(messages) when none of its events is among them.
// Messages carry the ID of the event they render.
func unansweredStart(messages []*types.Message, unanswered []*llmx.Event) int {
	ids := make(map[string]struct{}, len(unanswered))
	for _, event := range unanswered {
		ids[event.ID] = struct{}{}
	}
	for index, message := range messages {
		if _, ok := ids[message.ID]; ok {
			return index
		}
	}
	return len(messages)
}

func isBridge(message *types.Message) bool {
	return message.GetState(summaryUserPromptsState) != ""
}

// isToolImages tells the user message that shows the images a tool returned
// (see llmx.ImagesMessageSuffix): it belongs to the tool step before it and
// is not something the user said.
func isToolImages(message *types.Message) bool {
	return strings.HasSuffix(message.ID, llmx.ImagesMessageSuffix)
}

// summarize returns the bridge standing for messages[:end]; a message follows
// them. When they are more than the model takes at once, the oldest part that
// fits is summarized first and its bridge leads what is left, until one
// bridge stands for all of them. The size of a part is found by halving on
// the context overflow the model reports, so nothing depends on how well
// tokens are estimated, and a history that fits costs a single call.
func (i *interceptor) summarize(
	ctx context.Context,
	model *llmx.Model,
	messages []*types.Message,
	end int,
) (*types.Message, error) {
	cut := end
	for {
		// A part followed by an assistant message ends inside a user turn.
		bridge, err := i.bridge(ctx, model, messages[:cut], messages[cut].Role == types.MessageRoleAssistant)
		switch {
		case err == nil && cut == end:
			return bridge, nil
		case err == nil:
			messages = append([]*types.Message{bridge}, messages[cut:]...)
			end -= cut - 1
			cut = end
		case !types.IsContextLengthError(err):
			return nil, err
		default:
			if cut = halve(messages, cut); cut == 0 {
				return nil, err
			}
		}
	}
}

// halve returns a cut about half way into messages[:cut], or zero when there
// is none. A cut never parts tool results, or the images they returned, from
// the call before them, and leaves more than a lone bridge to summarize: each
// part then takes in at least one message, so summarizing in parts ends.
func halve(messages []*types.Message, cut int) int {
	least := 1
	if isBridge(messages[0]) {
		least = 2
	}
	valid := func(at int) bool {
		return messages[at].Role != types.MessageRoleTool && !isToolImages(messages[at])
	}
	half := max(cut/2, least)
	for at := half; at >= least; at-- {
		if at < cut && valid(at) {
			return at
		}
	}
	for at := half + 1; at < cut; at++ {
		if valid(at) {
			return at
		}
	}
	return 0
}

// bridgeParams is what the SummaryBridge template renders.
type bridgeParams struct {
	// ComposedUserPrompts are the newest user prompts the bridge replaces.
	ComposedUserPrompts []string
	Summary             string
	// InProgress reports that the last composed user prompt is still being
	// worked on in the messages after the bridge.
	InProgress bool
}

// bridge has the model summarize history and returns the message that stands
// for it from now on.
func (i *interceptor) bridge(
	ctx context.Context,
	model *llmx.Model,
	history []*types.Message,
	inProgress bool,
) (*types.Message, error) {
	summary, err := i.snapshot(ctx, model, history)
	if err != nil {
		return nil, err
	}

	prompts := make([]string, 0)
	for _, message := range history {
		// A bridge of an earlier summary stands for the prompts it replaced,
		// its own text is not a user prompt.
		if carried := message.GetState(summaryUserPromptsState); carried != "" {
			var earlier []string
			if err := json.Unmarshal([]byte(carried), &earlier); err != nil {
				return nil, err
			}
			prompts = append(prompts, earlier...)
			continue
		}
		if message.Role == types.MessageRoleUser && !isToolImages(message) {
			if prompt := userPromptText(message); prompt != "" {
				prompts = append(prompts, prompt)
			}
		}
	}
	prompts = prompts[max(0, len(prompts)-summaryUserPromptsLimit):]

	bridgeTemplate, err := template.New("bridge").Funcs(sprig.FuncMap()).Parse(i.options.SummaryBridge)
	if err != nil {
		return nil, err
	}
	var text bytes.Buffer
	if err := bridgeTemplate.Execute(&text, &bridgeParams{
		ComposedUserPrompts: prompts,
		Summary:             summary,
		InProgress:          inProgress,
	}); err != nil {
		return nil, err
	}

	bridge := types.NewTextMessage(types.MessageRoleUser, text.String())
	if i.options.SummaryBridgeTag != "" {
		bridge = types.NewTextMessage(types.MessageRoleUser, "", i.options.SummaryBridgeTag, text.String())
	}
	carried, err := json.Marshal(prompts)
	if err != nil {
		return nil, err
	}
	bridge.SetState(summaryUserPromptsState, string(carried))
	return bridge, nil
}

// snapshot asks the model for the state snapshot of history.
func (i *interceptor) snapshot(ctx context.Context, model *llmx.Model, history []*types.Message) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, i.options.SummaryTimeout)
	defer cancel()

	messages := make([]*types.Message, 0, len(history)+1)
	messages = append(append(messages, history...), types.NewTextMessage(types.MessageRoleUser, summaryRequest))
	// The reasoning level is left to the model: the instruction reasons in a
	// scratchpad, and a thinking budget would compete with the snapshot for
	// the output tokens.
	options := []types.CompletionOption{types.CompletionWithInstructions(i.options.SummaryInstruction)}
	// The summary reads close to a whole context window. Streamed, the
	// response keeps flowing while it is generated; a plain call stays
	// silent until the end and a gateway on the way may cut it as idle. The
	// completion comes back whole either way.
	completion, err := model.Completion(ctx, messages, append(options,
		types.CompletionWithStreamingFunc(func(context.Context, *types.Completion) error { return nil }),
	)...)
	if errors.Is(err, types.ErrUnsupported) {
		// The provider cannot stream and said so before sending anything.
		completion, err = model.Completion(ctx, messages, options...)
	}
	if err != nil {
		return "", err
	}
	if completion == nil || completion.Message == nil {
		return "", errors.New("summary model returned no message")
	}

	summary := completion.Message.Text()
	if index := strings.Index(summary, summarySnapshotTag); index >= 0 {
		summary = summary[index:]
	}
	if summary == "" {
		return "", fmt.Errorf("summary model returned no text")
	}
	return summary, nil
}

func userPromptText(message *types.Message) string {
	if text := message.Text(); text != "" {
		return text
	}
	var files []string
	for _, part := range message.Parts {
		if part == nil {
			continue
		}
		if part.File != nil {
			label := part.File.Name
			if label == "" {
				label = part.File.MIMEType
			}
			files = append(files, label)
		}
		if part.Text != nil {
			files = append(files, part.Text.Instruction[llmx.AttachedFileTag]...)
		}
	}
	if len(files) == 0 {
		return ""
	}
	return "[attached: " + strings.Join(files, "; ") + "]"
}
