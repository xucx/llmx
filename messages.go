package llmx

import (
	"sort"
	"strconv"
	"strings"

	"github.com/xucx/llmx/types"
)

// BuildMessages renders the conversation the model sees as the messages a
// provider takes: the summary of the newest Compact, if any, then the
// admitted events it did not cover. Message IDs are the event IDs, so a
// message maps back to its event (interceptors such as compress rely on it).
// It is the only place events become provider messages.
func BuildMessages(s *State) []*types.Message {
	if s == nil {
		return nil
	}
	visible := s.Admitted[s.Context:]
	messages := make([]*types.Message, 0, len(visible)+1)
	if s.Summary != nil {
		messages = append(messages, s.Summary)
	}
	// Images returned by the tool results of the run being rendered. They
	// wait for the run to end: providers require the results of parallel
	// tool calls to follow one another, with nothing in between.
	var images []*types.Message
	for _, event := range visible {
		if message := eventMessage(event); message != nil {
			if message.Role != types.MessageRoleTool {
				messages = append(messages, images...)
				images = nil
			}
			messages = append(messages, message)
		}
		if message := toolImagesMessage(event); message != nil {
			images = append(images, message)
		}
	}
	return append(messages, images...)
}

// ImagesMessageSuffix is appended to a ToolResult event's ID to name the
// user message that carries the images it returned.
const ImagesMessageSuffix = ":images"

// AttachedFileTag names the instruction tag BuildMessages uses to describe a
// URI-referenced File to the model.
const AttachedFileTag = "attached-file"

// toolImagesMessage shows the images a tool returned. Providers accept
// pictures only in user messages, so they go in one with the event's ID plus
// ImagesMessageSuffix, which BuildMessages places after the run of tool
// results the event belongs to.
func toolImagesMessage(event *Event) *types.Message {
	if event.ToolResult == nil || len(event.ToolResult.Images) == 0 || event.ToolResult.Error != "" {
		return nil
	}
	name := event.ToolResult.Name
	if name == "" {
		name = event.ToolResult.CallID
	}
	message := &types.Message{ID: event.ID + ImagesMessageSuffix, Role: types.MessageRoleUser}
	message.Parts = append(message.Parts, &types.MessagePart{
		Text: &types.MessageText{Text: "Images returned by tool " + name + ":"},
	})
	for _, url := range event.ToolResult.Images {
		if url == "" {
			continue
		}
		message.Parts = append(message.Parts, &types.MessagePart{
			ImageURL: &types.MessageImageURL{URL: url},
		})
	}
	return message
}

func eventMessage(event *Event) *types.Message {
	switch {
	case event.Input != nil:
		message := &types.Message{ID: event.ID, Role: types.MessageRoleUser}
		for _, content := range event.Input.Content {
			switch {
			case content.Text != "":
				message.Parts = append(message.Parts, &types.MessagePart{
					Text: &types.MessageText{Text: content.Text, Instruction: instructionMap(content.Instruction)},
				})
			case content.ImageURL != "":
				message.Parts = append(message.Parts, &types.MessagePart{
					ImageURL: &types.MessageImageURL{URL: content.ImageURL},
				})
				if len(content.Instruction) > 0 {
					message.Parts = append(message.Parts, &types.MessagePart{
						Text: &types.MessageText{Instruction: instructionMap(content.Instruction)},
					})
				}
			case content.File != nil:
				if content.File.Data != "" {
					message.Parts = append(message.Parts, &types.MessagePart{
						File: &types.MessageFile{
							Name:     content.File.Name,
							MIMEType: content.File.MIMEType,
							Data:     content.File.Data,
						},
					})
					if len(content.Instruction) > 0 {
						message.Parts = append(message.Parts, &types.MessagePart{
							Text: &types.MessageText{Instruction: instructionMap(content.Instruction)},
						})
					}
				} else {
					ins := instructionMap(content.Instruction)
					if ins == nil {
						ins = make(map[string][]string, 1)
					}
					ins[AttachedFileTag] = append(ins[AttachedFileTag], formatAttachedFile(content.File))
					message.Parts = append(message.Parts, &types.MessagePart{
						Text: &types.MessageText{Instruction: ins},
					})
				}
			case len(content.Instruction) > 0:
				// Instruction-only content: shown to the model as tagged
				// text, invisible to Input.Text() (a UI keeps it out of the
				// user's bubble).
				message.Parts = append(message.Parts, &types.MessagePart{
					Text: &types.MessageText{Instruction: instructionMap(content.Instruction)},
				})
			}
		}
		if len(message.Parts) == 0 {
			return nil
		}
		return message
	case event.Reply != nil:
		reply := event.Reply
		message := &types.Message{ID: event.ID, Role: types.MessageRoleAssistant}
		if reply.Reasoning != "" {
			message.Parts = append(message.Parts, &types.MessagePart{
				Reasoning: &types.MessageReasoning{Text: reply.Reasoning},
			})
		}
		if reply.Text != "" {
			message.Parts = append(message.Parts, &types.MessagePart{
				Text: &types.MessageText{Text: reply.Text},
			})
		}
		for _, call := range reply.ToolCalls {
			message.Parts = append(message.Parts, &types.MessagePart{
				ToolCall: &types.MessageToolCall{
					ID:               call.ID,
					Type:             types.ToolTypeFunction,
					Name:             call.Name,
					Arguments:        call.Arguments,
					ThoughtSignature: call.ThoughtSignature,
				},
			})
		}
		if len(message.Parts) == 0 {
			return nil
		}
		return message
	case event.ToolResult != nil:
		result := event.ToolResult
		instruction := instructionMap(result.Instruction)
		return &types.Message{ID: event.ID, Role: types.MessageRoleTool, Parts: []*types.MessagePart{{
			ToolResult: &types.MessageToolResult{
				ID:          result.CallID,
				Name:        result.Name,
				Result:      result.Value,
				Error:       result.Error,
				Instruction: instruction,
				Final:       result.Final,
			},
		}}}
	}
	return nil
}

// instructionMap converts event instructions to the provider form.
func instructionMap(source map[string]string) map[string][]string {
	if len(source) == 0 {
		return nil
	}
	instruction := make(map[string][]string, len(source))
	for key, value := range source {
		instruction[key] = []string{value}
	}
	return instruction
}

func formatAttachedFile(file *File) string {
	var attrs []string
	if file.Name != "" {
		attrs = append(attrs, "name="+strconv.Quote(file.Name))
	}
	if file.URI != "" {
		attrs = append(attrs, "uri="+strconv.Quote(file.URI))
	}
	if file.MIMEType != "" {
		attrs = append(attrs, "mime_type="+strconv.Quote(file.MIMEType))
	}
	if file.Size > 0 {
		attrs = append(attrs, "size="+strconv.FormatInt(file.Size, 10))
	}
	if len(file.Meta) > 0 {
		keys := make([]string, 0, len(file.Meta))
		for key := range file.Meta {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			attrs = append(attrs, key+"="+strconv.Quote(file.Meta[key]))
		}
	}
	return strings.Join(attrs, " ")
}

// ToolSpecsToTypes converts tool declarations to the provider tool type.
func ToolSpecsToTypes(specs []ToolSpec) []*types.Tool {
	tools := make([]*types.Tool, 0, len(specs))
	for _, spec := range specs {
		tools = append(tools, types.NewFunctionTool(spec.Name, spec.Description, spec.Parameters))
	}
	return tools
}
