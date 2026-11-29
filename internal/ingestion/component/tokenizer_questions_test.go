//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

package component

import (
	"context"
	"slices"
	"testing"

	"ragflow/internal/ingestion/component/schema"
)

type questionInputEmbedder struct{ calls [][]string }

func (*questionInputEmbedder) MaxTokens() int              { return 1024 }
func (*questionInputEmbedder) BatchSize() int              { return 16 }
func (*questionInputEmbedder) Trim(s string) (string, int) { return s, 1 }
func (e *questionInputEmbedder) Encode(_ context.Context, inputs []string) ([]EmbeddingResult, error) {
	e.calls = append(e.calls, slices.Clone(inputs))
	out := make([]EmbeddingResult, len(inputs))
	for i := range out {
		out[i] = EmbeddingResult{Vector: []float64{1, 0}, TokenCount: 1}
	}
	return out, nil
}

func TestTokenizerUsesExtractedQuestionKeywords(t *testing.T) {
	const body = "The line runs continuously."
	const questions = "Can the line stop?\nWhen is restart allowed?"
	for _, tc := range []struct {
		name   string
		fields []string
		direct string
		want   string
	}{
		{"questions only", []string{"questions"}, "", questions},
		{"questions then text", []string{"questions", "text"}, "", questions + body},
		{"explicit questions win", []string{"questions"}, "What is the cycle time?", "What is the cycle time?"},
		{"text only", []string{"text"}, "", body},
	} {
		t.Run(tc.name, func(t *testing.T) {
			provider := &questionInputEmbedder{}
			c, err := NewTokenizerComponentWithResolver(map[string]any{
				"search_method": []string{"embedding"},
				"fields":        tc.fields,
			}, func(context.Context, string, string) (Embedder, string, error) {
				return provider, "test-embedding", nil
			})
			if err != nil {
				t.Fatal(err)
			}
			chunk := map[string]any{
				"text":         body,
				"question_kwd": []string{"Can the line stop?", "When is restart allowed?"},
				"question_tks": "test question tokens",
			}
			if tc.direct != "" {
				chunk["questions"] = tc.direct
			}
			output, err := c.Invoke(t.Context(), nil, map[string]any{
				"name":          "doc.md",
				"kb_id":         "test-kb",
				"output_format": "chunks",
				"chunks":        []map[string]any{chunk},
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(provider.calls) != 2 || !slices.Equal(provider.calls[1], []string{tc.want}) {
				t.Fatalf("embedding calls = %q; want title and content %q", provider.calls, tc.want)
			}
			chunks, ok := schema.ChunkCarrierToMaps(output["chunks"])
			if !ok || len(chunks) != 1 || chunks[0]["q_2_vec"] == nil || chunks[0]["question_tks"] != "test question tokens" {
				t.Fatalf("want vector and preserved question tokens, got %#v", chunks)
			}
		})
	}
}
