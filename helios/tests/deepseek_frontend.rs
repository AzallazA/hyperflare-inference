/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(feature = "server")]
use flare_helios::{frontend, model, scheduler};
#[path = "support/frontend.rs"]
mod support;
use deepseek_recipe_core::{conversation::Conversation, messages::InputMessage};
use deepseek_recipe_encoding::{PromptEncoding, dsv41::DeepseekV41Encoding};
use flare_helios::frontend::{Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder};
use serde_json::{Map, json};
use sha2::{Digest, Sha256};

#[test]
#[ignore = "requires FLARE_DEEPSEEK_TEST_SNAPSHOT pointing to DeepSeek-V4.1-Flash-1017"]
fn numeric_effort_matches_python_reference_bytes_and_checkpoint_token_ids() {
    let root = std::path::PathBuf::from(std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT").unwrap());
    let asset = |path: std::path::PathBuf| Asset {
        sha256: format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
        path,
        range: None,
    };
    let tokens = support::tokens(&asset(root.join("tokenizer_config.json"))).unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: asset(root.join("tokenizer.json")),
            tokens: tokens.clone(),
            chat_template: None,
        },
        Map::new(),
        &FrontendSettings {
            tokenizer: tokens,
            eos_token_ids: vec![],
            prompt_encoder: PromptEncoder::DeepseekV41,
            image_placeholder_token_id: None,
            template_encoding: Default::default(),
            image: None,
        },
    )
    .unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("support/deepseek41_numeric_effort.json")).unwrap();
    let prompt = frontend
        .render_chat(
            fixture["messages"].as_array().unwrap(),
            fixture["options"].as_object().unwrap(),
        )
        .unwrap();
    assert_eq!(prompt.text, fixture["rendered"].as_str().unwrap());
    assert_eq!(
        serde_json::to_value(prompt.token_ids).unwrap(),
        fixture["token_ids"]
    );
}

#[test]
#[ignore = "requires FLARE_DEEPSEEK_TEST_SNAPSHOT pointing to the DeepSeek checkpoint"]
fn official_encoder_renders_and_initializes_native_output_state() {
    let root = std::path::PathBuf::from(std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT").unwrap());
    let asset = |path: std::path::PathBuf| Asset {
        sha256: format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
        path,
        range: None,
    };
    let tokens = support::tokens(&asset(root.join("tokenizer_config.json"))).unwrap();
    let settings = FrontendSettings {
        tokenizer: tokens.clone(),
        eos_token_ids: vec![],
        prompt_encoder: PromptEncoder::DeepseekV41,
        image_placeholder_token_id: None,
        template_encoding: Default::default(),
        image: None,
    };
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: asset(root.join("tokenizer.json")),
            tokens,
            chat_template: None,
        },
        Map::new(),
        &settings,
    )
    .unwrap();
    let mut canonical = Conversation {
        messages: vec![InputMessage::User {
            content: deepseek_recipe_core::prompt::Prompt::plain("Hello"),
            image_sources: vec![],
        }],
        ..Default::default()
    };
    let messages = [json!({"role":"user", "content":"Hello"})];
    let mut options = Map::new();
    options.insert("add_generation_prompt".into(), true.into());
    let prompt = frontend.render_chat(&messages, &options).unwrap();
    assert_eq!(
        prompt.text,
        DeepseekV41Encoding::new()
            .render_conversation(&canonical)
            .prompt
    );
    assert!(prompt.text.contains("Reasoning Effort: 75"));
    assert!(!prompt.token_ids.is_empty());
    let delimiters =
        model::reasoning_delimiter_tokens(&frontend, &support::contract("deepseek41").frontend)
            .unwrap();
    assert_eq!(delimiters, [(128821, "<think>".to_owned()), (128822, "</think>".to_owned())]);
    let output = flare_helios::model::prepare_output(
        &support::model_config(support::contract("deepseek41")),
        &frontend,
        &prompt,
        &messages,
        &options,
        false,
        &delimiters,
    )
    .unwrap();
    assert!((output.content.start == flare_helios::output::tagged::OutputStart::Reasoning));
    assert!(output.control_tokens.contains(&(128825, "｜DSML｜".to_owned())));
    options.insert("enable_thinking".into(), false.into());
    let prompt = frontend.render_chat(&messages, &options).unwrap();
    canonical.thinking_mode = false;
    assert_eq!(
        prompt.text,
        DeepseekV41Encoding::new()
            .render_conversation(&canonical)
            .prompt
    );
    assert!(!prompt.text.contains("Reasoning Effort:"));
    let output = flare_helios::model::prepare_output(
        &support::model_config(support::contract("deepseek41")),
        &frontend,
        &prompt,
        &messages,
        &options,
        false,
        &delimiters,
    )
    .unwrap();
    assert!(!(output.content.start == flare_helios::output::tagged::OutputStart::Reasoning));
}

#[test]
#[ignore = "requires FLARE_DEEPSEEK_TEST_SNAPSHOT pointing to DeepSeek-V4.1"]
fn real_deepseek_vocab_fast_tokenizer_matches_hf_tokenizers_bit_exact() {
    let root = std::path::PathBuf::from(std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT").unwrap());
    let tok_path = root.join("tokenizer.json");
    let tok_bytes = std::fs::read(&tok_path).unwrap();
    let hf_tok = tokenizers::Tokenizer::from_bytes(&tok_bytes).unwrap();
    let asset = |path: std::path::PathBuf| Asset {
        sha256: format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
        path,
        range: None,
    };
    let tokens = support::tokens(&asset(root.join("tokenizer_config.json"))).unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: asset(tok_path),
            tokens: tokens.clone(),
            chat_template: None,
        },
        Map::new(),
        &FrontendSettings {
            tokenizer: tokens,
            eos_token_ids: vec![],
            prompt_encoder: PromptEncoder::DeepseekV41,
            image_placeholder_token_id: None,
            template_encoding: Default::default(),
            image: None,
        },
    )
    .unwrap();

    let mut long_code_and_prose = String::with_capacity(96 * 1024);
    for i in 0..900 {
        long_code_and_prose.push_str(&format!(
            "Turn {i}: Inspect `fn schedule(pos: usize) -> usize` (1234567890) café 日本語 😀\n    \n\t\n"
        ));
    }
    let single_line = "alpha beta gamma delta 0123456789 _ident.field+bar ".repeat(1200);
    let cases = [
        ("short_mixed", "Hello, world! 1234567890 café 日本語・テスト 😀\r\n   \t\nend"),
        ("indented_blanks", "alpha\n    \nbeta\n\t\ngamma\n \r\ndelta\n\u{00A0}\nepsilon"),
        ("long_multiline_96k", long_code_and_prose.as_str()),
        ("long_singleline_60k", single_line.as_str()),
    ];
    for (label, text) in cases {
        let expected = hf_tok.encode(text, false).unwrap();
        let actual = frontend.encode(text, false).unwrap();
        assert_eq!(
            actual.as_slice(),
            expected.get_ids(),
            "{label}: Frontend::encode token IDs diverged from HF tokenizers on real DS4.1 vocab"
        );
    }

    // Also verify multi-turn DeepSeek chat rendering (zero-offset parallel span path vs build_prefix path).
    let messages: Vec<serde_json::Value> = (0..24)
        .map(|i| {
            let body = format!(
                "Turn {i}: The quick brown fox jumps over 1234567890 lazy dogs! Café 日本語 😀\n{}",
                "fn compute_step(x: u64) -> u64 { x.wrapping_mul(31) ^ 0x55 }\n".repeat(32)
            );
            json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": body
            })
        })
        .collect();
    let options = Map::new();
    let stateless = frontend.render_chat(&messages, &options).unwrap();
    let (with_prefix, _, _) = frontend
        .render_chat_with_prefix(&messages, &options, None)
        .unwrap();
    assert_eq!(stateless.text, with_prefix.text);
    assert_eq!(stateless.token_ids, with_prefix.token_ids);
    assert_eq!(stateless.message_boundaries, with_prefix.message_boundaries);
}
