function ok = bb_check_report(name, err, tol)
%BB_CHECK_REPORT  Print one line of a correctness check and return err <= tol.
ok = err <= tol;
status = 'ok'; if ~ok, status = 'FAIL'; end
fprintf('%-62s err = %8.1e  [%s]\n', name, err, status);
end
