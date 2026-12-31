The build helper temporarily stages the selected Windows LibTorch headers and
import libraries here. DLLs remain in the shared RLBot bot pack. The generated
manifest records SDK contents for Bob's build cache; don't commit staged SDKs.
