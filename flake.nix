{
  description = "LMDL: Language-Model Domain Language";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          python312
          python312Packages.setuptools
          python312Packages.numpy
          python312Packages.pydantic
          python312Packages.pytest
          python312Packages.black
          python312Packages.sphinx
          python312Packages.furo
          python312Packages.python-lsp-server
          python312Packages.pyflakes
        ];

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
          git config core.hooksPath .githooks
          if [ -d ".venv" ]; then
            source .venv/bin/activate
          fi
        '';
      };
    };
}
