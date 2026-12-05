window.SmolLM2PrefixLab = (function () {
  "use strict";

  var roleStart = ["<|im_start|>", 1];
  var newline = ["Ċ", 198];
  var messageEnd = [["<|im_end|>", 2], newline];
  var systemMessage = [
    roleStart, ["system", 9690], newline, ["You", 2683], ["Ġare", 359], ["Ġa", 253],
    ["Ġhelpful", 5356], ["ĠAI", 5646], ["Ġassistant", 11173], ["Ġnamed", 3365],
    ["ĠSm", 3511], ["ol", 308], ["LM", 34519], [",", 28], ["Ġtrained", 7018],
    ["Ġby", 411], ["ĠH", 407], ["ugging", 19712], ["ĠFace", 8182],
  ].concat(messageEnd);
  var userHeader = [roleStart, ["user", 4093], newline];
  var assistantHeader = [roleStart, ["ass", 520], ["istant", 9531], newline];
  var hello = ["Hello", 19556];
  var bang = ["!", 17];
  var question = ["?", 47];
  var originalUserMessage = userHeader.concat([hello, bang], messageEnd);
  var original = systemMessage.concat(originalUserMessage, assistantHeader);
  var edits = {
    punctuation: { message: "Hello?", tokens: [hello, question] },
    space: { message: " Hello!", tokens: [["ĠHello", 38699], bang] },
    append: {
      message: "Hello! How are you?",
      tokens: [hello, bang, ["ĠHow", 1073], ["Ġare", 359], ["Ġyou", 346], question],
    },
  };

  function showTokens(container, tokens) {
    container.replaceChildren(...tokens.map(function ([piece, id]) {
      var chip = document.createElement("span");
      var text = document.createElement("strong");
      var label = document.createElement("small");
      chip.className = "final-token";
      chip.dataset.tokenId = id;
      text.textContent = piece;
      label.textContent = "ID " + id;
      chip.append(text, label);
      return chip;
    }));
  }

  function mount(baseline, lab) {
    showTokens(baseline.querySelector("#smollm2-system-tokens"), systemMessage);
    showTokens(baseline.querySelector("#smollm2-user-tokens"), originalUserMessage);
    showTokens(baseline.querySelector("#smollm2-assistant-tokens"), assistantHeader);
    baseline.hidden = false;

    var edit = lab.querySelector("#smollm2-edit");
    var message = lab.querySelector("#smollm2-message");
    var prediction = lab.querySelector("#smollm2-prediction");
    var answer = lab.querySelector("#smollm2-answer");
    var status = lab.querySelector("#smollm2-status");
    var matching = lab.querySelector("#smollm2-matching");
    var remainder = lab.querySelector("#smollm2-remainder");

    function hideAnswer() {
      answer.hidden = true;
      status.textContent = "";
    }

    function changeEdit() {
      message.textContent = JSON.stringify(edits[edit.value].message);
      prediction.value = "";
      hideAnswer();
    }

    lab.querySelector("form").addEventListener("submit", function (event) {
      event.preventDefault();
      var edited = systemMessage.concat(userHeader, edits[edit.value].tokens, messageEnd, assistantHeader);
      var shared = 0;
      while (shared < original.length && shared < edited.length && original[shared][1] === edited[shared][1]) {
        shared++;
      }
      var guess = prediction.valueAsNumber;
      var feedback = guess === shared ? "Correct. " : "Your prediction was " + guess + ". ";
      showTokens(matching, edited.slice(0, shared));
      showTokens(remainder, edited.slice(shared));
      answer.hidden = false;
      status.textContent = feedback + "The first " + shared + " token IDs match. At position " + (shared + 1) +
        ", the original has ID " + original[shared][1] + " and the edited prompt has ID " + edited[shared][1] + ".";
    });

    edit.addEventListener("change", changeEdit);
    prediction.addEventListener("input", hideAnswer);
    changeEdit();
    lab.hidden = false;
  }

  return { mount: mount };
})();
